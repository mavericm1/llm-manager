// pkgsStatic musl smoke test.
//
// Exercises C++17 <thread>, <atomic>, <vector> and <iostream> so static
// libstdc++ / pthread linking under musl is actually tested, then prints a
// deterministic stdout that the pkgsStatic-smoke check compares byte for
// byte.
#include <atomic>
#include <iostream>
#include <thread>
#include <vector>

int main() {
  std::cout << "smoke: c++17 static ok\n";

  std::atomic<long> sum{0};
  std::vector<std::thread> workers;
  workers.reserve(8);
  for (long i = 1; i <= 8; ++i) {
    workers.emplace_back([&sum, i] { sum.fetch_add(i * i, std::memory_order_relaxed); });
  }
  for (auto &worker : workers) {
    worker.join();
  }

  // 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 = 204
  std::cout << "sum=" << sum.load() << "\n";
  std::cout << "hello from std::iostream on musl static\n";
  return 0;
}