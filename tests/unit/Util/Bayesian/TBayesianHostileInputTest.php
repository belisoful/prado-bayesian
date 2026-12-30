<?php

use Belisoful\Prado\Util\Bayesian\Classifier\TBernoulliNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Classifier\TComplementNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Classifier\TNaiveBayesClassifier;
use Belisoful\Prado\Util\Bayesian\Storage\TMemoryBayesianStorage;
use Belisoful\Prado\Util\Bayesian\Storage\TSqlBayesianStorage;
use Belisoful\Prado\Util\Bayesian\TBayesianRecommender;
use Belisoful\Prado\Util\Bayesian\TBayesianTagger;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TNGramTokenizer;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TRegexTokenizer;
use Belisoful\Prado\Web\Services\TBayesianService;
use PHPUnit\Framework\Attributes\DataProvider;
use Prado\Exceptions\TInvalidDataValueException;

/**
 * Covers what one document or one request may cost, and that a model which is refused leaves
 * the classifier alone.
 */
class TBayesianHostileInputTest extends PHPUnit\Framework\TestCase
{
	/**
	 * @param int $bytes
	 * @return string Numbers that all land in one slot of a PHP array.
	 */
	private static function collidingText(int $bytes): string
	{
		$text = '';
		for ($i = 1; strlen($text) < $bytes; $i++) {
			$text .= ($i * 131072) . ' ';
		}
		return $text;
	}

	private static function cpu(callable $work): float
	{
		$start = getrusage();
		$work();
		$end = getrusage();
		return $end['ru_utime.tv_sec'] - $start['ru_utime.tv_sec'] + ($end['ru_utime.tv_usec'] - $start['ru_utime.tv_usec']) / 1e6;
	}

	private static function assertRefused(string $code, callable $work): TInvalidDataValueException
	{
		try {
			$work();
		} catch (TInvalidDataValueException $e) {
			self::assertSame($code, $e->getErrorCode());
			return $e;
		}
		self::fail('expected ' . $code);
	}

	/** @return array<string, array{0:class-string<TNaiveBayesClassifier>}> */
	public static function classifiers(): array
	{
		return [
			'multinomial' => [TNaiveBayesClassifier::class],
			'bernoulli' => [TBernoulliNaiveBayes::class],
			'complement' => [TComplementNaiveBayes::class],
		];
	}

	/** @param class-string<TNaiveBayesClassifier> $class */
	private static function trained(string $class = TNaiveBayesClassifier::class): TNaiveBayesClassifier
	{
		$classifier = new $class();
		$classifier->trainOne('liked', 'red hat red shoes 131072 blue');
		$classifier->trainOne('disliked', 'green scarf 131072 262144 blue blue');
		return $classifier;
	}

	private static function perToken(TNaiveBayesClassifier $source): TNaiveBayesClassifier
	{
		$storage = new TSqlBayesianStorage();
		$storage->setConnectionString('sqlite::memory:');
		$storage->setMode(TSqlBayesianStorage::MODE_TOKEN);
		$source->setStorage($storage);
		$source->setName('m');
		$source->save();
		$loaded = new ($source::class)();
		$loaded->setStorage($storage);
		$loaded->load('m');
		return $loaded;
	}

	public function testTheDocumentLimitsHaveDefaultsAndCanBeRemoved(): void
	{
		$classifier = new TNaiveBayesClassifier();
		self::assertSame(1048576, $classifier->getMaxDocumentBytes());
		self::assertSame(10000, $classifier->getMaxDocumentTokens());
		$classifier->setMaxDocumentBytes(-1);
		$classifier->setMaxDocumentTokens(-1);
		self::assertSame(0, $classifier->getMaxDocumentBytes());
		self::assertSame(0, $classifier->getMaxDocumentTokens());
		$classifier->trainOne('a', str_repeat('word ', 220000));
		$classifier->trainOne('a', array_map(static fn (int $i): string => 'w' . $i, range(1, 10001)));
		self::assertSame(2, $classifier->getVocabulary()->getTotalDocuments());
	}

	public function testADocumentOverTheByteLimitIsRefusedEverywhere(): void
	{
		$classifier = self::trained();
		$classifier->setMaxDocumentBytes(10);
		$classifier->trainOne('liked', '1234567890');
		$documents = $classifier->getVocabulary()->getTotalDocuments();
		foreach (['trainOne', 'untrainOne'] as $method) {
			self::assertRefused('bayesian_document_too_large', static fn () => $classifier->$method('liked', '12345678901'));
		}
		foreach (['classify', 'score', 'logScores', 'isSpam', 'tokenize'] as $method) {
			$e = self::assertRefused('bayesian_document_too_large', static fn () => $classifier->$method('12345678901'));
			self::assertStringContainsString('11 bytes and the limit is 10', $e->getErrorMessage());
		}
		self::assertSame($documents, $classifier->getVocabulary()->getTotalDocuments());
	}

	public function testTheTokenLimitCountsDistinctTokens(): void
	{
		$classifier = self::trained();
		$classifier->setMaxDocumentTokens(3);
		self::assertCount(8, $classifier->tokenize('aa bb cc aa bb cc aa bb'));
		$e = self::assertRefused('bayesian_document_too_large', static fn () => $classifier->score('aa bb cc dd'));
		self::assertStringContainsString('4 or more distinct tokens and the limit is 3', $e->getErrorMessage());
		self::assertRefused('bayesian_document_too_large', static fn () => $classifier->trainOne('liked', ['aa', 'bb', 'cc', 'dd']));
	}

	public function testTheTokenLimitIsExactAcrossALongDocument(): void
	{
		// Every token twice, far apart, so that both copies are counted in different batches.
		$tokens = array_map(static fn (int $i): string => 'w' . $i, range(1, 40000));
		$tokens = array_merge($tokens, $tokens);
		$classifier = self::trained();
		$classifier->setMaxDocumentTokens(40000);
		self::assertSame($tokens, $classifier->tokenize($tokens));
		$classifier->setMaxDocumentTokens(39999);
		self::assertRefused('bayesian_document_too_large', static fn () => $classifier->tokenize($tokens));
	}

	/** @return array<string, array{0:string, 1:bool}> */
	public static function largeDocuments(): array
	{
		mt_srand(1);
		$distinct = '';
		while (strlen($distinct) < TNaiveBayesClassifier::DEFAULT_MAX_DOCUMENT_BYTES) {
			$distinct .= base_convert((string) mt_rand(60466176, 2147483647), 10, 36);
		}
		$sentence = 'the quick brown fox jumps over the lazy dog and runs away. ';
		return [
			'repeated n-grams' => [str_repeat($sentence, 20000), true],
			'distinct n-grams' => [$distinct, false],
		];
	}

	#[DataProvider('largeDocuments')]
	public function testNGramsOfADocumentAtTheByteLimitFitTheDefaultMemory(string $text, bool $accepted): void
	{
		$text = substr($text, 0, TNaiveBayesClassifier::DEFAULT_MAX_DOCUMENT_BYTES - 1) . 'z';
		$tokenizer = new TNGramTokenizer();
		$tokenizer->setN(5);
		$classifier = self::trained();
		$classifier->setTokenizer($tokenizer);
		$before = memory_get_usage();
		memory_reset_peak_usage();
		if ($accepted) {
			$classifier->score($text);
		} else {
			self::assertRefused('bayesian_document_too_large', static fn () => $classifier->score($text));
		}
		// Both took 184 MB before, and PHP's default memory_limit is 128 MB.
		self::assertLessThan(($accepted ? 48 : 90) * 1048576, memory_get_peak_usage() - $before);
	}

	public function testTheTaggerKeepsTheClassifiersLimits(): void
	{
		$tagger = new TBayesianTagger();
		$tagger->train(['php'], 'escape the query');
		$tagger->getClassifier()->setMaxDocumentTokens(2);
		self::assertRefused('bayesian_document_too_large', static fn () => $tagger->train(['php'], 'aa bb cc'));
		self::assertRefused('bayesian_document_too_large', static fn () => $tagger->tag(['aa', 'bb', 'cc']));
		self::assertSame(['php'], $tagger->getLabels());
	}

	/** @param class-string<TNaiveBayesClassifier> $class */
	#[DataProvider('classifiers')]
	public function testScoringSeveralDocumentsEqualsScoringEachAlone(string $class): void
	{
		$documents = [
			'context' => 'red hat blue 131072 red',
			'longer' => 'red hat blue 131072 red red green',
			'shorter' => 'red hat',
			'tail moved' => 'red hat 131072 blue blue',
			'other' => 'scarf',
			'empty' => '',
			'again' => 'red hat blue 131072 red',
			7 => ['red', 'hat', 'red'],
		];
		foreach ([new TRegexTokenizer(), null, new TNGramTokenizer()] as $tokenizer) {
			$classifier = new $class();
			if ($tokenizer !== null) {
				$classifier->setTokenizer($tokenizer);
			}
			$classifier->trainOne('liked', 'red hat red shoes 131072 blue');
			$classifier->trainOne('disliked', 'green scarf 131072 262144 blue blue');
			foreach ([$classifier, self::perToken($classifier)] as $model) {
				$alone = [];
				foreach ($documents as $key => $document) {
					$fresh = clone $model;
					$alone[$key] = $fresh->score($document);
				}
				self::assertSame($alone, $model->scoreEach($documents));
			}
		}
	}

	public function testScoringSeveralDocumentsRecoversFromARefusedOne(): void
	{
		$classifier = self::trained();
		$classifier->setMaxDocumentBytes(20);
		$expected = $classifier->score('red hat');
		self::assertRefused('bayesian_document_too_large', static fn () => $classifier->scoreEach(['red shoes', str_repeat('x', 21)]));
		self::assertSame($expected, $classifier->score('red hat'));
	}

	/** @param class-string<TNaiveBayesClassifier> $class */
	#[DataProvider('classifiers')]
	public function testRankingCostsOneContextHoweverManyCandidates(string $class): void
	{
		$coverage = function_exists('xdebug_info') && in_array('coverage', xdebug_info('mode'), true);
		$context = self::collidingText(65000);
		$candidates = array_map(static fn (int $i): string => 'candidate' . $i, range(1, 40));
		foreach ([self::trained($class), self::perToken(self::trained($class))] as $classifier) {
			$recommender = new TBayesianRecommender();
			$recommender->setClassifier($classifier);
			$one = self::cpu(static fn () => $recommender->recommend([$context], ['candidate']));
			$many = self::cpu(static function () use ($recommender, $context, $candidates, &$ranked): void {
				$ranked = $recommender->recommend([$context], $candidates);
			});
			self::assertEqualsCanonicalizing($candidates, array_keys($ranked));
			// Counting the context again for each candidate costs 40 times the one.  Collecting
			// coverage slows PHP code but not its hash tables, so the times say nothing then.
			if (!$coverage) {
				self::assertLessThan(12 * max($one, 0.05), $many);
			}
		}
	}

	public function testRankingEqualsScoringContextAndCandidateTogether(): void
	{
		$classifier = self::trained();
		$recommender = new TBayesianRecommender();
		$recommender->setClassifier($classifier);
		$expected = [];
		foreach (['blue', 'green scarf', '131072'] as $candidate) {
			$expected[$candidate] = $classifier->score('red hat ' . $candidate)['liked'];
		}
		arsort($expected);
		self::assertSame($expected, $recommender->recommend(['red', 'hat'], ['blue', ' green scarf ', '131072', 'blue', ' ']));
	}

	public function testCharacterNGramsOfMultibyteTextTakeLinearTime(): void
	{
		$tokenizer = new TNGramTokenizer();
		$seconds = self::cpu(static function () use ($tokenizer, &$tokens): void {
			$tokens = $tokenizer->tokenize(str_repeat('é', 60000));
		});
		self::assertCount(60002, $tokens);
		self::assertSame('ééé', $tokens[30000]);
		// It took about 6 s before.
		self::assertLessThan(1.0, $seconds);
	}

	public function testWordNGramsJoinTheirWords(): void
	{
		$tokenizer = new TNGramTokenizer();
		$tokenizer->setCharacters(false);
		self::assertSame(['one two six', 'two six ten'], $tokenizer->tokenize('one two six ten'));
	}

	public function testTheServiceLimitsAllCandidatesTogether(): void
	{
		$service = new TBayesianService();
		$service->setClassifier(self::trained());
		$service->setMaxTextLength(10);
		$result = $service->runService(['action' => 'recommend', 'context' => ['red'], 'candidates' => ['hat12', 'shoes']]);
		self::assertCount(2, $result['scores']);
		$e = self::assertRefused('bayesian_service_text_too_long', static fn () => $service->runService(['action' => 'recommend', 'context' => ['red'], 'candidates' => ['hat12', 'shoes', 'x']]));
		self::assertStringContainsString("'candidates'", $e->getErrorMessage());
	}

	public function testARefusedModelLeavesTheClassifierAsItWas(): void
	{
		$storage = new TMemoryBayesianStorage();
		$other = new TNaiveBayesClassifier();
		$other->setStorage($storage);
		$other->setName('other');
		$other->getTokenizer()->setMinLength(5);
		$other->setAlpha(0.25);
		$other->trainOne('cats', 'purring kittens');
		$other->save();
		$payload = $storage->load('other');

		$broken = [];
		$broken['tokenizer class'] = $payload;
		$broken['tokenizer class']['tokenizer']['class'] = 'stdClass';
		$broken['tokenizer pattern'] = $payload;
		$broken['tokenizer pattern']['tokenizer']['config']['pattern'] = '/(/';
		$broken['calibration'] = $payload;
		$broken['calibration']['calibration'] = ['temperature' => -1.0];
		$broken['format'] = ['formatVersion' => 99] + $payload;
		$broken['kind'] = ['kind' => 'bernoulli-naive-bayes'] + $payload;

		$classifier = self::trained();
		$classifier->setStorage($storage);
		$classifier->setName('mine');
		$tokenizer = $classifier->getTokenizer();
		$document = 'red hat blue';
		$scores = $classifier->score($document);
		foreach ($broken as $what => $state) {
			$storage->save($what, $state);
			$refused = false;
			try {
				$classifier->load($what);
			} catch (TInvalidDataValueException $e) {
				$refused = true;
			}
			if (!$refused) {
				// What the calibration import tolerates is no refusal; every other one is.
				self::assertSame('calibration', $what);
				$classifier = self::trained();
				$classifier->setStorage($storage);
				$classifier->setName('mine');
				$tokenizer = $classifier->getTokenizer();
				continue;
			}
			self::assertSame($scores, $classifier->score($document), $what);
			self::assertSame('mine', $classifier->getName(), $what);
			self::assertSame(1.0, $classifier->getAlpha(), $what);
			self::assertSame($tokenizer, $classifier->getTokenizer(), $what);
		}
		$classifier->load('other');
		self::assertSame($other->score('purring kittens'), $classifier->score('purring kittens'));
		self::assertSame($tokenizer, $classifier->getTokenizer(), 'a tokenizer of the saved class is configured in place');
	}

	public function testAPayloadModelLoadsAfterAPerTokenOne(): void
	{
		$classifier = self::perToken(self::trained());
		$tokenStorage = $classifier->getStorage();
		$memory = new TMemoryBayesianStorage();
		$whole = new TNaiveBayesClassifier();
		$whole->setStorage($memory);
		$whole->setName('whole');
		$whole->trainOne('cats', 'purring kittens');
		$whole->save();
		$classifier->setStorage($memory);
		$classifier->load('whole');
		self::assertSame($whole->score('kittens'), $classifier->score('kittens'));
		$classifier->trainOne('cats', 'whiskers');
		self::assertSame(2, $tokenStorage->loadTokenMeta('m')['totalDocuments'], 'the per-token model is left alone');
	}
}
