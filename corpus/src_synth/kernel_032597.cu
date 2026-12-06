// task: Image binarization (int8, Otsu's method, histogram)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data (char), width: image width (int), height: image height (int), output: output binary image data (char)
// bounds: width and height must be positive, input and output must have sufficient memory allocated
// launch: threads per block (16x16) is recommended for efficiency

__device__ int histogram[256];

__device__ void accumulateHistogram(char* input, int width, int height) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < width * height) {
        atomicAdd(&histogram[input[tid] + 128], 1); // OOB read: accessing histogram[256]
    }
    __syncthreads();
}

__device__ int calculateThreshold(int* histogram, int width, int height) {
    int totalPixels = width * height;
    int sum = 0;
    for (int i = 0; i < 256; ++i) {
        sum += histogram[i];
    }
    float mean = static_cast<float>(sum) / totalPixels;
    
    float betweenClassVarianceMax = -1.0f;
    int threshold = -1;
    float sumA = 0, sumB = 0, weightA = 0, weightB = 0;
    
    for (int i = 0; i < 256; ++i) {
        weightA += histogram[i];
        if (weightA == 0) continue;
        
        sumA += static_cast<float>(i) * histogram[i];
        float meanA = sumA / weightA;
        
        weightB = totalPixels - weightA;
        if (weightB == 0) break;
        
        sumB -= static_cast<float>(i) * histogram[i];
        float meanB = sumB / weightB;
        
        float varianceBetween = weightA * weightB * (meanA - meanB) * (meanA - meanB);
        if (varianceBetween > betweenClassVarianceMax) {
            betweenClassVarianceMax = varianceBetween;
            threshold = i;
        }
    }
    
    return threshold;
}

__device__ void binarizeImage(char* input, char* output, int width, int height, int threshold) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < width * height) {
        output[tid] = input[tid] > static_cast<char>(threshold) ? 255 : 0;
    }
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Initialize histogram
    if (tid == 0) {
        for (int i = 0; i < 256; ++i) {
            histogram[i] = 0;
        }
    }
    __syncthreads();
    
    // Accumulate histogram
    accumulateHistogram(input, width, height);
    
    // Calculate threshold
    int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalThreadId == 0) {
        int threshold = calculateThreshold(histogram, width, height);
        
        // Binarize image
        binarizeImage(input, output, width, height, threshold);
    }
}
