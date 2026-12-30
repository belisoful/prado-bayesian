<?php

use Belisoful\Prado\Util\Bayesian\Classifier\TNaiveBayesClassifier;
use Belisoful\Prado\Util\Bayesian\Classifier\TBernoulliNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Storage\IBayesianTokenStorage;
use Belisoful\Prado\Util\Bayesian\Storage\TRedisBayesianStorage;
use Belisoful\Prado\Util\Bayesian\Storage\TSqlBayesianStorage;
use PHPUnit\Framework\Attributes\DataProvider;
use Prado\Exceptions\TInvalidDataValueException;
use Prado\Exceptions\TInvalidOperationException;

require_once(__DIR__ . '/../../../test_tools/BayesianBackends.php');

/**
 * Covers what the SQL and Redis storages do when something goes wrong: a write that fails half
 * way, a name the database cannot hold, words withdrawn that were never there, and a password
 * that must not be printed.
 */
class TBayesianStorageFaultTest extends PHPUnit\Framework\TestCase
{
	/** @var TSqlBayesianStorage[] Storages on a server, whose tables are dropped after the test. */
	private array $_sql = [];

	/** @var array<int, array{0:\Redis, 1:string}> A plain client and the key pattern to clear. */
	private array $_redis = [];

	protected function tearDown(): void
	{
		foreach ($this->_sql as $storage) {
			foreach (['', '_tokens', '_categories', '_vocab', '_counters', '_hist', '_journal', '_folded'] as $suffix) {
				$storage->getDbConnection()->createCommand('DROP TABLE IF EXISTS ' . $storage->getTable() . $suffix)->execute();
			}
		}
		foreach ($this->_redis as [$client, $pattern]) {
			foreach ($client->keys($pattern) as $key) {
				$client->del($key);
			}
		}
		$this->_sql = [];
		$this->_redis = [];
	}

	private function sql(string $driver, string $mode = TSqlBayesianStorage::MODE_TOKEN): TSqlBayesianStorage
	{
		BayesianBackends::requireBackend($this, in_array($driver, extension_loaded('pdo') ? \PDO::getAvailableDrivers() : [], true), 'pdo_' . $driver . ' driver not available');
		$storage = new TSqlBayesianStorage();
		$storage->setMode($mode);
		if ($driver === 'sqlite') {
			$storage->setConnectionString('sqlite::memory:');
			return $storage;
		}
		$env = 'BAYESIAN_' . strtoupper($driver);
		$dsn = BayesianBackends::dsn($env . '_DSN');
		BayesianBackends::requireBackend($this, $dsn !== null, $env . '_DSN is not configured');
		$storage->setConnectionString((string) $dsn);
		$storage->setUsername(BayesianBackends::credential($env . '_USER'));
		$storage->setPassword(BayesianBackends::credential($env . '_PASSWORD'));
		$storage->setTable('bayes_f' . str_replace('.', '', uniqid('', true)));
		$this->_sql[] = $storage;
		return $storage;
	}

	private function client(): \Redis
	{
		BayesianBackends::requireBackend($this, extension_loaded('redis'), 'redis extension not available');
		$client = new \Redis();
		try {
			$client->connect('127.0.0.1', 6379, 0.5);
		} catch (\Throwable $e) {
			BayesianBackends::requireBackend($this, false, 'No reachable Redis at 127.0.0.1:6379: ' . $e->getMessage());
		}
		return $client;
	}

	private function redis(string $mode = TRedisBayesianStorage::MODE_TOKEN, string $clientPrefix = ''): TRedisBayesianStorage
	{
		$prefix = 'fault-' . uniqid('', true) . ':';
		$client = $this->client();
		$this->_redis[] = [$this->client(), $clientPrefix . $prefix . '*'];
		if ($clientPrefix !== '') {
			$client->setOption(\Redis::OPT_PREFIX, $clientPrefix);
		}
		$storage = new TRedisBayesianStorage();
		$storage->setRedis($client);
		$storage->setKeyPrefix($prefix);
		$storage->setIndexKey($prefix . 'models');
		$storage->setMode($mode);
		return $storage;
	}

	private function backend(string $backend): IBayesianTokenStorage
	{
		return $backend === 'redis' ? $this->redis() : $this->sql($backend);
	}

	/** @return array<string, array{0:string}> */
	public static function backends(): array
	{
		return ['sqlite' => ['sqlite'], 'mysql' => ['mysql'], 'pgsql' => ['pgsql'], 'redis' => ['redis']];
	}

	/** @return array<string, array{0:string}> */
	public static function sqlDrivers(): array
	{
		return array_diff_key(self::backends(), ['redis' => true]);
	}

	/** @param class-string<TNaiveBayesClassifier> $class */
	private function model(IBayesianTokenStorage $storage, string $class = TNaiveBayesClassifier::class): TNaiveBayesClassifier
	{
		$classifier = new $class();
		$classifier->setStorage($storage);
		$classifier->setName('m');
		$classifier->trainOne('spam', 'cheap cheap pills');
		$classifier->trainOne('spam', 'cheap watches');
		$classifier->trainOne('ham', 'team meeting');
		$classifier->save();
		$loaded = new $class();
		$loaded->setStorage($storage);
		$loaded->load('m');
		return $loaded;
	}

	#[DataProvider('backends')]
	public function testWithdrawingWordsThatWereNeverTrainedTakesNothingAway(string $backend): void
	{
		$storage = $this->backend($backend);
		$classifier = $this->model($storage);
		$reference = new TNaiveBayesClassifier();
		foreach ([['spam', 'cheap cheap pills'], ['spam', 'cheap watches'], ['ham', 'team meeting']] as [$category, $document]) {
			$reference->trainOne($category, $document);
		}
		$document = implode(' ', array_map(static fn (int $i): string => 'unknown' . $i, range(1, 450))) . ' pills pills pills';
		$classifier->untrainOne('spam', $document);
		$reference->untrainOne('spam', $document);

		$categories = $storage->loadTokenCategories('m');
		self::assertSame(['documentCount' => 1, 'totalTokens' => 4], $categories['spam'], 'only the one "pills" was there to take');
		self::assertSame($reference->getVocabulary()->getCategory('spam')->getTotalTokens(), $categories['spam']['totalTokens']);
		self::assertSame(['documentCount' => 1, 'totalTokens' => 2], $categories['ham']);
		self::assertSame($reference->score('cheap team watches'), $classifier->score('cheap team watches'));
	}

	#[DataProvider('backends')]
	public function testTotalsMoveWithoutTokenDeltasToo(string $backend): void
	{
		$storage = $this->backend($backend);
		$this->model($storage);
		$storage->applyDeltas('m', 'spam', [], [], ['documentCount' => 0, 'totalTokens' => -2]);
		self::assertSame(3, $storage->loadTokenCategories('m')['spam']['totalTokens']);
		$storage->applyDeltas('m', 'spam', ['cheap' => ['count' => -1]], [], ['totalTokens' => -1]);
		self::assertSame(2, $storage->loadTokenCategories('m')['spam']['totalTokens']);
	}

	public function testASqlDeleteThatFailsRemovesNothing(): void
	{
		$storage = $this->sql('sqlite');
		$classifier = $this->model($storage);
		$scores = $classifier->score('cheap team');
		$connection = $storage->getDbConnection();
		$table = $storage->getTable();
		foreach ([$table, $table . '_tokens', $table . '_categories'] as $blocked) {
			$connection->createCommand("CREATE TRIGGER stop BEFORE DELETE ON {$blocked} BEGIN SELECT RAISE(ABORT, 'stopped'); END")->execute();
			try {
				$storage->delete('m');
				self::fail('the trigger refuses the delete');
			} catch (\Prado\Exceptions\TDbException $e) {
				self::assertStringContainsString('stopped', $e->getMessage());
			}
			$connection->createCommand('DROP TRIGGER stop')->execute();
			self::assertNull($connection->getCurrentTransaction());
			$again = new TNaiveBayesClassifier();
			$again->setStorage($storage);
			$again->load('m');
			self::assertSame($scores, $again->score('cheap team'), $blocked);
		}
		$storage->delete('m');
		foreach (['_tokens', '_categories', '_vocab', '_counters'] as $suffix) {
			self::assertSame('0', (string) $connection->createCommand('SELECT COUNT(*) FROM ' . $table . $suffix)->queryScalar());
		}
	}

	#[DataProvider('sqlDrivers')]
	public function testASqlDeleteJoinsTheApplicationsTransaction(string $driver): void
	{
		$storage = $this->sql($driver);
		$this->model($storage);
		$transaction = $storage->getDbConnection()->beginTransaction();
		$storage->delete('m');
		self::assertFalse($storage->exists('m'));
		self::assertTrue($transaction->getActive());
		$transaction->rollBack();
		self::assertTrue($storage->exists('m'));
		self::assertSame(3, $storage->loadTokenMeta('m')['totalDocuments']);
		$storage->delete('m');
		self::assertSame([], $storage->list());
		self::assertSame([], $storage->loadTokenCategories('m'));
	}

	#[DataProvider('sqlDrivers')]
	public function testANameWithANullByteNeverReachesAnotherModel(string $driver): void
	{
		$storage = $this->sql($driver, TSqlBayesianStorage::MODE_PAYLOAD);
		$storage->save('alice', ['x' => 1]);
		$name = "alice\0evil";
		if ($driver === 'pgsql') {
			foreach ([
				static fn () => $storage->save($name, ['x' => 2]),
				static fn () => $storage->load($name),
				static fn () => $storage->exists($name),
				static fn () => $storage->delete($name),
			] as $call) {
				try {
					$call();
					self::fail('PostgreSQL cannot hold the name');
				} catch (TInvalidDataValueException $e) {
					self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
				}
			}
		} else {
			$storage->save($name, ['x' => 2]);
			self::assertSame(['x' => 2], $storage->load($name));
			$storage->delete($name);
		}
		self::assertSame(['x' => 1], $storage->load('alice'));
	}

	#[DataProvider('sqlDrivers')]
	public function testTokensWithNullBytesStayApart(string $driver): void
	{
		$storage = $this->sql($driver);
		$classifier = new TNaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->setName('m');
		$classifier->trainOne('spam', ["a\0b", "a\0c", 'a']);
		$classifier->trainOne('ham', ["a\0c"]);
		$classifier->save();
		$loaded = new TNaiveBayesClassifier();
		$loaded->setStorage($storage);
		$loaded->load('m');
		foreach (["a\0b", "a\0c", 'a'] as $token) {
			self::assertSame($classifier->score([$token]), $loaded->score([$token]));
		}
		if ($driver === 'pgsql') {
			$this->expectException(TInvalidDataValueException::class);
			$loaded->trainOne("spam\0x", 'word');
		}
	}

	public function testARedisModelCannotTakeTheKeyOfTheIndex(): void
	{
		foreach ([TRedisBayesianStorage::MODE_PAYLOAD, TRedisBayesianStorage::MODE_TOKEN] as $mode) {
			$storage = $this->redis($mode);
			$classifier = new TNaiveBayesClassifier();
			$classifier->setStorage($storage);
			$classifier->trainOne('spam', 'cheap');
			$classifier->setName('keep');
			$classifier->save();
			$classifier->setName('models');
			try {
				$classifier->save();
				self::fail('the model would replace the index');
			} catch (TInvalidDataValueException $e) {
				self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
			}
			self::assertSame(['keep'], $storage->list());
		}
	}

	public function testARedisWriteThatFailsInPartIsReported(): void
	{
		$storage = $this->redis();
		$classifier = $this->model($storage);
		$key = $storage->getKeyPrefix() . 'm:__t:cheap';
		$storage->getRedis()->del($key);
		$storage->getRedis()->set($key, 'not a hash');
		foreach ([static fn () => $classifier->trainOne('spam', 'cheap'), static fn () => $classifier->untrainOne('spam', 'cheap')] as $write) {
			try {
				$write();
				self::fail('one command of the transaction fails');
			} catch (TInvalidOperationException $e) {
				self::assertSame('bayesian_storage_redis_write_failed', $e->getErrorCode());
			}
		}
		$reader = new TNaiveBayesClassifier();
		$reader->setStorage($storage);
		$reader->load('m');
		try {
			$reader->score('cheap');
			self::fail('the statistics of the token cannot be read');
		} catch (TInvalidOperationException $e) {
			self::assertSame('bayesian_storage_redis_read_failed', $e->getErrorCode());
		}
		self::assertSame(\Redis::ATOMIC, $storage->getRedis()->getMode());
	}

	public function testARedisClientWithAPrefixOfItsOwn(): void
	{
		$storage = $this->redis(clientPrefix: 'app-' . uniqid('', true) . ':');
		$classifier = $this->model($storage, TBernoulliNaiveBayes::class);
		[$plain, $pattern] = $this->_redis[0];
		self::assertNotSame([], $plain->keys($pattern));
		$histograms = $storage->loadTokenHistograms('m', ['d']);
		self::assertNotSame([], $histograms);
		$storage->rebuildTokenHistograms('m', ['d']);
		self::assertEquals($histograms, $storage->loadTokenHistograms('m', ['d']), 'a recount finds the token hashes');
		$classifier->untrainOne('spam', 'cheap watches');
		self::assertSame(['documentCount' => 1, 'totalTokens' => 3], $storage->loadTokenCategories('m')['spam']);
		$storage->delete('m');
		self::assertSame([], $plain->keys($pattern), 'nothing of the model is left');
	}

	public function testATrainingWriteLeavesNoHelperKeyBehind(): void
	{
		$storage = $this->redis();
		$classifier = $this->model($storage);
		$classifier->trainOne('spam', 'cheap');
		$classifier->untrainOne('spam', 'cheap unknown');
		self::assertSame(0, $storage->getRedis()->exists($storage->getKeyPrefix() . 'm:__removed'));
	}

	public function testPasswordsAreNotPrinted(): void
	{
		$storage = new TSqlBayesianStorage();
		self::assertNull((static fn (array $state) => $state["\0" . TSqlBayesianStorage::class . "\0_password"])($storage->__debugInfo()));
		$storage->setConnectionString('sqlite::memory:');
		$storage->setUsername('reader');
		$storage->setPassword('hunter2');
		$storage->getDbConnection();
		$shown = print_r($storage, true);
		self::assertStringNotContainsString('hunter2', $shown);
		self::assertStringContainsString('reader', $shown);
		self::assertSame('hunter2', $storage->getPassword());
		if (extension_loaded('redis')) {
			$redis = new TRedisBayesianStorage();
			$redis->setPassword('hunter2');
			self::assertStringNotContainsString('hunter2', print_r($redis, true));
		}
	}
}
