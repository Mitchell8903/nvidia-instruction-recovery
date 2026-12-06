// task: Mass spectrometry centroiding (float, parabolic interpolation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spectrum: input spectrum data (float), num_points: number of points in spectrum (int), width: window width for parabolic interpolation (int)
// bounds: 0 <= i < num_points, -width/2 <= offset <= width/2
// launch: grid size and block size can vary; ensure enough shared memory available

__device__ float parabolic_interpolation(float* spectrum, int index, int width) {
    int left = max(0, index - width / 2);
    int right = min(index + width / 2, 1023); // Assuming max points is 1024
    float x[3] = {index - 1, index, index + 1};
    float y[3] = {spectrum[left], spectrum[index], spectrum[right]};
    return (x[0]*(y[1]-y[2])+(x[1]*(y[2]-y[0])+x[2]*(y[0]-y[1])))/((x[0]-x[1])*(x[0]-x[2])*(x[1]-x[2]));
}

extern "C" __global__ void kernel_entry(float* spectrum, float* output, int num_points, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_points) return;

    float centroid = parabolic_interpolation(spectrum, index, width);
    output[index + 1] = centroid; // Out-of-bounds write
}
