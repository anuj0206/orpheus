#pragma once

#include "runtime/stream.hpp"

namespace orpheus {
// The captured arguments borrow their device allocations. The owning
// workspace must keep them stable until the final replay has drained.
class Graph {
public:
    Graph() = default;
    ~Graph() { if (exec_) cudaGraphExecDestroy(exec_); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    bool ready() const noexcept { return exec_ != nullptr; }

    template<class Enqueue>
    void capture(const Stream& stream, Enqueue enqueue) {
        if (ready()) throw std::logic_error("graph already instantiated");
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
        try {
            enqueue();
        } catch (...) {
            // Even an invalidated capture must be ended to recover the stream.
            cudaStreamEndCapture(stream.get(), &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream.get(), &graph));
        cudaGraphExec_t instance{};
        const auto status = cudaGraphInstantiate(&instance, graph, 0);
        cudaGraphDestroy(graph);
        check(status);
        exec_ = instance;
    }

    void launch(const Stream& stream) const {
        if (!ready()) throw std::logic_error("graph not instantiated");
        check(cudaGraphLaunch(exec_, stream.get()));
    }

private:
    cudaGraphExec_t exec_{};
};
} // namespace orpheus
