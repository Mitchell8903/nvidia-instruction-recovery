// task: Generate uniform float numbers (Lagged Fibonacci Generator) per thread.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* output, const int seed1, const int seed2, const int num_elements) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements) {
        long long index = tid;
        int a = seed1, b = seed2;
        for (int i = 0; i < 32; ++i) {
            a = (a ^ b) << (b & 31);
            b = (b ^ a) >> ((~b) & 31);
        }
        output[index] = (float)a / INT_MAX; // Injected WAW data race
    }
}
