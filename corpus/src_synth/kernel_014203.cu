// task: 2D forward Db4 DWT row-wise on float data (out-of-place)
// injection_type: oob_write

// args:   data(in): input 2D array of floats, shape [rows][cols], aligned to cache line size
// bounds: rows and cols must be multiples of 4 for Db4 DWT to apply
// launch: gridDim.x = rows / 4; blockDim.x = cols
extern "C" __global__ void kernel_entry(float* data, float* temp, int rows, int cols) {
    const int row = blockIdx.x * 4 + threadIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.y;

    if (row >= rows || col >= cols) return;

    const int offset = row * cols + col;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = data[offset];
    __syncthreads();

    // Apply Db4 DWT coefficients
    const float a1 = 0.5f;
    const float b1 = 0.5f * sqrt(2.0f);
    const float c1 = 0.5f * (1.0f + 1.0f / sqrt(2.0f));
    const float d1 = 0.5f * (1.0f - 1.0f / sqrt(2.0f));

    if (threadIdx.x == 0) {
        temp[offset] = a1 * (sdata[0] + sdata[cols]);
        temp[offset + cols] = b1 * (sdata[0] - sdata[cols]);
        temp[offset + 2 * cols] = c1 * (sdata[1] + sdata[cols + 1]); // Injected out-of-bounds write
        temp[offset + 3 * cols] = d1 * (sdata[1] - sdata[cols + 1]);
    } else if (threadIdx.x == 1) {
        temp[offset] = a1 * (sdata[0] + sdata[cols]);
        temp[offset + cols] = b1 * (sdata[0] - sdata[cols]);
        temp[offset + 2 * cols] = c1 * (sdata[2] + sdata[cols + 2]); // Injected out-of-bounds write
        temp[offset + 3 * cols] = d1 * (sdata[2] - sdata[cols + 2]);
    } else if (threadIdx.x == 2) {
        temp[offset] = a1 * (sdata[0] + sdata[cols]);
        temp[offset + cols] = b1 * (sdata[0] - sdata[cols]);
        temp[offset + 2 * cols] = c1 * (sdata[3] + sdata[cols + 3]); // Injected out-of-bounds write
        temp[offset + 3 * cols] = d1 * (sdata[3] - sdata[cols + 3]);
    } else if (threadIdx.x == 3) {
        temp[offset] = a1 * (sdata[0] + sdata[cols]);
        temp[offset + cols] = b1 * (sdata[0] - sdata[cols]);
        temp[offset + 2 * cols] = c1 * (sdata[4] + sdata[cols + 4]); // Injected out-of-bounds write
        temp[offset + 3 * cols] = d1 * (sdata[4] - sdata[cols + 4]);
    }

    __syncthreads();
}
