// task: Generate random numbers using a permutation function on thread ID and frame (uint thread_id, uint frame_num, uint output_random).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   thread_id: index of the thread in the block
//         frame_num: current frame number
//         output_random: pointer to store the generated random number
// bounds: 0 <= thread_id < blockDim.x * gridDim.x
//         0 <= frame_num < UINT_MAX
// launch: Any valid grid and block size

__device__ uint permute(uint x, uint y) {
    x += (y << 16u);
    x ^= x >> 8u;
    x += 0x9e3779b9u + y;
    x ^= x >> 4u;
    x *= 271828183u;
    x ^= x >> 16u;
    return x;
}

extern "C" __global__ void kernel_entry(uint thread_id, uint frame_num, uint *output_random) {
    const unsigned long long global_index = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    output_random[global_index] = permute(thread_id, frame_num);
}
