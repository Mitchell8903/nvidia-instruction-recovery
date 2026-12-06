// task: Compute 2D surface runoff using precipitation and infiltration (float).
// injection_type: waw_data_race

// args:   precip: float array of precipitation data, infil: float array of infiltration data, runoff: float array to store the computed runoff
// bounds: precip and infil have the same dimensions (n x m), runoff must be allocated to hold the same dimensions
// launch: 2D grid with dim3(gridDim) = ceil(n / blockDim.x) * ceil(m / blockDim.y)

extern "C" __global__ void kernel_entry(float* precip, float* infil, float* runoff, int n, int m) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= m) {
        return;
    }

    float p = precip[row * m + col];
    float i = infil[row * m + col];

    float r = p - i;
    if (r < 0.0f) {
        r = 0.0f;
    }

    runoff[row * m + col] = r;  // Injected non-atomic write
}
