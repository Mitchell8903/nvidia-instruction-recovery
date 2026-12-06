// task: Filter noisy point cloud using statistical outlier removal (float, shared memory).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input array of floats representing 3D point coordinates
// bounds: points is not null; numPoints > 0
// launch: grid-stride loop over all points; block size determines neighborhood radius

extern "C" __global__ void kernel_entry(float* points, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    __shared__ float sharedPoints[256 * 3]; // Adjust size based on block size
    int sharedIdx = threadIdx.x * 3;

    for (int i = 0; i < 3; ++i) {
        sharedPoints[sharedIdx + i] = points[idx * 3 + i];
    }

    float sumX = 0.0f, sumY = 0.0f, sumZ = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sumX += sharedPoints[i * 3];
        sumY += sharedPoints[i * 3 + 1];
        sumZ += sharedPoints[i * 3 + 2];
    }

    float meanX = sumX / blockDim.x;
    float meanY = sumY / blockDim.x;
    float meanZ = sumZ / blockDim.x;

    float sumDevX = 0.0f, sumDevY = 0.0f, sumDevZ = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        float devX = sharedPoints[i * 3] - meanX;
        float devY = sharedPoints[i * 3 + 1] - meanY;
        float devZ = sharedPoints[i * 3 + 2] - meanZ;
        sumDevX += devX * devX;
        sumDevY += devY * devY;
        sumDevZ += devZ * devZ;
    }

    float varianceX = sumDevX / blockDim.x;
    float varianceY = sumDevY / blockDim.x;
    float varianceZ = sumDevZ / blockDim.x;

    float threshold = 3.0f; // Number of standard deviations
    float deviationX = (x - meanX) / sqrt(varianceX);
    float deviationY = (y - meanY) / sqrt(varianceY);
    float deviationZ = (z - meanZ) / sqrt(varianceZ);

    if (abs(deviationX) > threshold || abs(deviationY) > threshold || abs(deviationZ) > threshold) {
        points[idx * 3] = 0.0f;
        points[idx * 3 + 1] = 0.0f;
        points[idx * 3 + 2] = 0.0f;
    }
}
