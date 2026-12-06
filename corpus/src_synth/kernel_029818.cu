// task: JFA propagation using `__ballot_sync` for active threads check (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input data, out: output data, size: number of elements to process
// bounds: size > 0, in and out are non-null pointers
// launch: grid stride loop with block size multiple of warp size

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads_per_block = blockDim.x;
    const int stride = gridDim.x * num_threads_per_block;

    for (long long i = static_cast<long long>(tid) + static_cast<long long>(bid) * stride; i < size; i += stride) {
        if (i >= 0 && i <= size) { // Out-of-bounds write vulnerability
            float value = in[i];
            int active_mask = __ballot_sync(0xFFFFFFFF, value > 0.0f);
            if (__popc(active_mask) > 0) {
                out[i] = value * 2.0f;
            } else {
                out[i] = -value;
            }
        }
    }
}
