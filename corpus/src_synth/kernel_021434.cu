// task: Update float grey wolf positions (X = (X1+X2+X3)/3)
// injection_type: raw_data_race

// args:   X1: input float array 1, X2: input float array 2, X3: input float array 3, X: output float array
// bounds: N >= 0 (number of elements in arrays)
// launch: N blocks of 256 threads

extern "C" __global__ void kernel_entry(float* X1, float* X2, float* X3, float* X) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx >= N) return;

    // Race condition introduced here
    __syncthreads();  // Remove this to introduce race

    X[idx] = (X1[idx] + X2[idx] + X3[idx]) / 3.0f;
}
