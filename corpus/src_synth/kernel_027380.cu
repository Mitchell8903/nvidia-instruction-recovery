// task: Determine most probable intra-prediction mode (MPM) for a block based on neighbors (int)
// injection_type: oob_write

// args:   int* mpm, const int* n1, const int* n2, const int* n3, const int* n4, const int* n5, const int* n6, const int* n7, const int* n8, int width, int height
// bounds: 0 <= i < height, 0 <= j < width; width and height are multiples of 16
// launch: block size is (16, 16); grid size is ((width + 15) / 16, (height + 15) / 16)

extern "C" __global__ void kernel_entry(int* mpm, const int* n1, const int* n2, const int* n3, const int* n4, const int* n5, const int* n6, const int* n7, const int* n8, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Local variables
    int min_error = INT_MAX;
    int best_mode = 0;

    // Calculate errors for each mode and find the best one
    for (int mode = 0; mode < 8; ++mode) {
        int error = 0;
        switch (mode) {
            case 0: error += abs(n1[y * width + x] - n4[y * width + x]); break;
            case 1: error += abs(n2[y * width + x] - n5[y * width + x]); break;
            case 2: error += abs(n3[y * width + x] - n6[y * width + x]); break;
            case 3: error += abs(n4[y * width + x] - n7[y * width + x]); break;
            case 4: error += abs(n5[y * width + x] - n8[y * width + x]); break;
            case 5: error += abs(n6[y * width + x] - n1[y * width + x]); break;
            case 6: error += abs(n7[y * width + x] - n2[y * width + x]); break;
            case 7: error += abs(n8[y * width + x] - n3[y * width + x]); break;
        }
        if (error < min_error) {
            min_error = error;
            best_mode = mode;
        }
    }

    // Write the result to global memory
    mpm[y * width + x + 1] = best_mode; // Out-of-bounds write by shifting index by +1
}
