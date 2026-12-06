// task: Batch update `int` inventory levels from a global array based on consumption events
// injection_type: safe

#include <cuda_runtime.h>

// args:   inv: input inventory levels; cons: consumption events; out: output updated inventory levels
// bounds: 0 <= i < num_items, 0 <= cons[i] <= inv[i]
// launch: N = num_items

__device__ void update_inventory(int& inv, int cons) {
    if (cons > inv) {
        inv = 0;
    } else {
        inv -= cons;
    }
}

extern "C" __global__ void kernel_entry(const int* inv, const int* cons, int* out, int num_items) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_items) {
        update_inventory(out[tid], cons[tid]);
    }
}
