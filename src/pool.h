#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vox {

// Minimal fixed-size thread pool with dynamic work distribution.
// parallel_for(n, fn) calls fn(i) for i in [0,n), possibly from many threads.
class ThreadPool {
public:
    explicit ThreadPool(size_t n = 0) {
        if (n == 0) {
            unsigned hw = std::thread::hardware_concurrency();
            n = hw ? hw : 1;
        }
        workers_.reserve(n);
        for (size_t i = 0; i < n; ++i) workers_.emplace_back([this] { workerLoop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const { return workers_.size(); }

    template <class F>
    void parallel_for(size_t n, F&& fn) {
        if (n == 0) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = std::forward<F>(fn);
            next_ = 0;
            total_ = n;
            ++generation_;
            active_ = workers_.size();
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(m_);
        doneCv_.wait(lk, [&] { return active_ == 0; });
        job_ = nullptr;
    }

private:
    void workerLoop() {
        uint64_t seenGen = 0;
        for (;;) {
            std::function<void(size_t)> job;
            size_t begin, end;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || (job_ != nullptr && generation_ != seenGen); });
                if (stop_ && !job_) return;
                if (!job_) continue;
                seenGen = generation_;
                job = job_;
                // Dynamic batching: keeps load balanced on uneven chunk costs.
                size_t batch = total_ / (workers_.size() * 8) + 1;
                begin = next_;
                end = begin + batch < total_ ? begin + batch : total_;
                next_ = end;
            }
            for (size_t i = begin; i < end; ++i) job(i);
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--active_ == 0) doneCv_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, doneCv_;
    std::function<void(size_t)> job_;
    size_t next_ = 0, total_ = 0, active_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

} // namespace vox
