// task: Extract 16x16 HH subband from Daubechies D2 wavelet coefficients for a specific wHash variant
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputCoefficients: pointer to float array of wavelet coefficients, 
//         width:         image width in pixels, 
//         height:        image height in pixels, 
//         outputHH:      pointer to float array where HH subband will be stored
// bounds: width and height must be multiples of 16
// launch: gridDim.x * blockDim.x must equal (width / 16), 
//         gridDim.y * blockDim.y must equal (height / 16)
extern "C" __global__ void kernel_entry(float* inputCoefficients, int width, int height, float* outputHH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 16 || y >= height / 16) return;

    const int inputIndex = y * (width / 8) + x;
    const int outputIndex = y * (width / 16) + x;

    // Extract HH subband
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const int coeffIndex = inputIndex * 4 + (j * 2 + i);
            outputHH[outputIndex * 16 + j * 8 + i] = inputCoefficients[coeffIndex]; // WAW race here
        }
    }
}
