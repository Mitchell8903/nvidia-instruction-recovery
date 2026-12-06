// task: Perform 1D integral of $f(x)$ defined by a piecewise function with many segments, XORShift32 RNG, per-thread state, and atomic float sum.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float piecewise_function(float x) {
    // Define your piecewise function here.
    if (x >= 0.0f && x < 1.0f) return sin(x);
    if (x >= 1.0f && x < 2.0f) return cos(x);
    return tan(x);
}

__device__ unsigned int xorshift32(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(float *result, unsigned int *rng_state, float start_x, float end_x, float step_size, long long num_segments) {
    long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_segments) return;

    float x = start_x + thread_id * step_size;
    float f_x = piecewise_function(x);
    unsigned int state = xorshift32(rng_state[thread_id]);

    float sum = 0.0f;
    for (long long i = 0; i < num_segments; ++i) {
        float x_i = start_x + i * step_size;
        float x_next = start_x + (i + 1) * step_size;
        float f_i = piecewise_function(x_i);
        float f_next = piecewise_function(x_next);

        float area = 0.5f * (x_next - x_i) * (f_i + f_next);
        sum += area;
    }

    // Introduce a write-after-write data race by removing the atomicAdd and replacing it with a plain non-atomic write
    *result += sum;  // Race condition here: multiple threads will unconditionally write to 'result'
}
