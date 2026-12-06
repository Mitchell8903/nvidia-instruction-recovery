// task: Fill a buffer (float) with a constant value representing initial asset price.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* output, int size, float init_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Inject WAW race: remove atomicAdd and simplify to non-atomic write
        output[idx] = init_value;  // Race condition here
        output[idx] = init_value;  // Race condition here
    }
}
