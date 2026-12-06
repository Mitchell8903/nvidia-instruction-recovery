// task: Advect `float` tracer using a positive-definite, flux-limited scheme.
// injection_type: divergent_thread

// args:   ptr_tracer: pointer to float tracer data
// bounds: grid is rectangular with periodic boundary conditions
// launch: 1D block size must be <= grid size

extern "C" __global__ void kernel_entry(float* ptr_tracer, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float tracer_current = ptr_tracer[x];
    float tracer_next = 0.0f;

    // Compute flux-limited update
    if (x > 0 && x < width - 1) {
        float flux_left = 0.5 * (tracer_current + ptr_tracer[x - 1]);
        float flux_right = 0.5 * (tracer_next + ptr_tracer[x + 1]);

        // Flux limiter
        float limiter = fmin(1.0f, fmax(0.0f, fmin(2.0f * tracer_current / (flux_left + flux_right), 2.0f)));

        tracer_next = tracer_current - limiter * (ptr_tracer[x] - ptr_tracer[x - 1]);
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Write back the updated tracer value
    ptr_tracer[x] = tracer_next;
}
