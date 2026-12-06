// task: Ring modulation (float, C[i] = A[i] * B[i], where B is carrier wave)
// injection_type: war_data_race

// args:   A - input signal, B - carrier wave, C - output signal
// bounds: none
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed __syncthreads() here to introduce WAR data race
        C[idx] = A[idx] * B[idx];
    }
}
