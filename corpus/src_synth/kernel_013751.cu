// task: Ultrasound beamforming, double, delay-and-sum for B-mode image, global memory for RF data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputRFData: double pointer to RF data, delays: int pointer to delay values, outputImage: double pointer to output image, width: int width of the image, height: int height of the image
// bounds: 0 <= x < width and 0 <= y < height
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(double* inputRFData, int* delays, double* outputImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
        long long index = static_cast<long long>(y) * width + i;
        int delay = delays[i];
        if (index + delay >= 0 && index + delay < width * height) {
            sum += inputRFData[index + delay];
        }
    }

    __syncthreads(); // Remove this line

    outputImage[y * width + x] = sum; // Race condition here
}
