// task: Extract `int` watermark from 2D FFT phase spectrum for `float` images using inverse modulation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   image: input float 2D image, phasespec: output int watermark, width: width of image, height: height of image
// bounds: image and phasespec are at least width x height in size
// launch: width * height blocks with one thread per pixel

extern "C" __global__ void kernel_entry(float* image, int* phasespec, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Extract phase from the FFT phase spectrum
        float phase = atan2(image[y * width + x], image[(y + height / 2) % height * width + x]);
        
        // Convert phase to int watermark using inverse modulation
        int watermark = static_cast<int>(phase * (1 << 15) / M_PI);
        
        // Inject WAW data race vulnerability by removing the atomicWrite guard
        phasespec[y * width + x] = watermark;
    }
}
