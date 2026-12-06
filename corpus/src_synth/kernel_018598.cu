// task: Apply Otsu's threshold to an `int8` image after value determination
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    int8_t value = input[index];

    // Apply Otsu's threshold
    float mean1 = 0, mean2 = 0, sum1 = 0, sum2 = 0, weight1 = 0, weight2 = 0;
    int count1 = 0, count2 = 0;

    for (int i = -3; i <= 4; ++i) { // Change from i <= 3 to i <= 4
        for (int j = -3; j <= 3; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            long long nindex = static_cast<long long>(ny) * width + nx;
            int8_t nvalue = input[nindex];

            count1++;
            sum1 += nvalue;

            for (int k = -3; k <= 4; ++k) { // Change from k <= 3 to k <= 4
                int nx2 = x + i + k;
                int ny2 = y + j + k;

                if (nx2 < 0 || nx2 >= width || ny2 < 0 || ny2 >= height) continue;

                long long nindex2 = static_cast<long long>(ny2) * width + nx2;
                int8_t nvalue2 = input[nindex2]; // Out-of-bounds read here

                count2++;
                sum2 += nvalue2;
            }
        }
    }

    weight1 = static_cast<float>(count1) / (width * height);
    mean1 = static_cast<float>(sum1) / count1;
    weight2 = static_cast<float>(count2) / (width * height);
    mean2 = static_cast<float>(sum2) / count2;

    float between = weight1 * weight2 * (mean1 - mean2) * (mean1 - mean2);

    if (between > 0.0f) {
        output[index] = value < mean1 ? -1 : 1;
    } else {
        output[index] = value;
    }
}
