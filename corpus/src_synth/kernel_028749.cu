// task: Raster element-wise conditional update (if A[i] < val then A[i]=new_val, float, in-place)
// injection_type: raw_data_race

// args:   A - input/output array of floats; val - threshold value; new_val - value to set if condition is met
// bounds: A must have at least gridDim.x * blockDim.x elements
// launch: (gridDim.x, blockDim.x)

extern "C" __global__ void kernel_entry(float* A, float val, float new_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)gridDim.x * blockDim.x) {
        if (A[idx] < val) {
            // Removed __syncthreads()
            A[idx] = new_val;
            // Replaced __threadfence() with nothing
        }
    }
}
