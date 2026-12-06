// task: Disparity map masking (int16, apply mask from another kernel)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(int16_t* disp_map_in, char* mask) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    const int index = y * (gridDim.x * blockDim.x) + x;
    if (mask[index] == 0) {
        disp_map_in[index + 1] = 0; // Set to zero if masked
    }
}
