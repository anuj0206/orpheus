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
        instantiate(graph);
    }

    // The first control kernel initializes the condition on every launch.
    // The last kernel in each iteration must always write the next condition.
    template<class Control, class Enqueue>
    void capture_while(const Stream& stream, Control control, Enqueue enqueue) {
        if (ready()) throw std::logic_error("graph already instantiated");
        cudaGraph_t graph{};
        check(cudaGraphCreate(&graph, 0));
        try {
            cudaGraphConditionalHandle handle{};
            check(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
            append(stream, graph, [&] { control(handle, true); });
            cudaGraphNode_t first{}, loop{};
            std::size_t count{};
            check(cudaGraphGetNodes(graph, nullptr, &count));
            if (count != 1) throw std::logic_error("expected one loop initializer");
            check(cudaGraphGetNodes(graph, &first, &count));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = handle;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            check(cudaGraphAddNode(&loop, graph, &first, nullptr, 1, &params));
            append(stream, params.conditional.phGraph_out[0], [&] {
                enqueue();
                control(handle, false);
            });
        } catch (...) {
            cudaGraphDestroy(graph);
            throw;
        }
        instantiate(graph);
    }

    void launch(const Stream& stream) const {
        if (!ready()) throw std::logic_error("graph not instantiated");
        check(cudaGraphLaunch(exec_, stream.get()));
    }

private:
    void instantiate(cudaGraph_t graph) {
        cudaGraphExec_t instance{};
        const auto status = cudaGraphInstantiate(&instance, graph, 0);
        cudaGraphDestroy(graph);
        check(status);
        exec_ = instance;
    }

    template<class Enqueue>
    static void append(const Stream& stream, cudaGraph_t graph, Enqueue enqueue) {
        check(cudaStreamBeginCaptureToGraph(stream.get(), graph, nullptr, nullptr, 0,
                                            cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured{};
        try {
            enqueue();
        } catch (...) {
            cudaStreamEndCapture(stream.get(), &captured);
            throw;
        }
        check(cudaStreamEndCapture(stream.get(), &captured));
    }

    cudaGraphExec_t exec_{};
};
} // namespace orpheus
