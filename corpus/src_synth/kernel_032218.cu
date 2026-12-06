// task: Contract graph edges for routing speedup (int, edge contraction step, atomicCAS).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: source array of int values, dest: destination array of int values, numEdges: number of edges, contractionStep: contraction step value as an int
// bounds: src and dest must be large enough to hold at least numEdges elements. All indices are non-negative.
// launch: gridDim.x * blockDim.x should be greater than or equal to numEdges

extern "C" __global__ void kernel_entry(int* src, int* dest, int numEdges, int contractionStep) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numEdges) {
        const int edgeValue = src[idx];
        // Swap the order of read and write
        dest[edgeValue] = contractionStep;  // Write before read
        const int contractedValue = atomicCAS(&dest[edgeValue], 0, contractionStep);
        if (contractedValue == 0) {
            dest[edgeValue] = contractionStep;
        }
    }
}
