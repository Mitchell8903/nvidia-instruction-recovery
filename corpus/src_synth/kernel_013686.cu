// task: CT projection data denoising, float, using a median filter on raw data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the raw CT projection data, float
//         output: pointer to the denoised CT projection data, float
//         width: width of the CT projection data, int
//         height: height of the CT projection data, int
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over all pixels, single block

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Define the neighborhood for median filter
        const int radius = 1;
        int count = 0;
        float neighbors[9];

        // Collect neighbors
        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                int nx = x + i;
                int ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    neighbors[count++] = input[ny * width + nx];
                }
            }
        }

        // Sort neighbors
        for (int i = 0; i < count - 1; ++i) {
            for (int j = 0; j < count - i - 1; ++j) {
                if (neighbors[j] > neighbors[j + 1]) {
                    float temp = neighbors[j];
                    neighbors[j] = neighbors[j + 1];
                    neighbors[j + 1] = temp;
                }
            }
        }

        // Write the median to output
        output[y * width + x] = neighbors[count / 2];
    }
}
