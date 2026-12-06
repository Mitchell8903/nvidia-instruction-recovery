// task: Bilinear 2D image interpolation using `__shfl_sync` to distribute source data to multiple threads
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* imgIn, int width, int height, float x, float y)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float fRow = floorf(y);
    float fCol = floorf(x);
    float uRow = y - fRow;
    float uCol = x - fCol;

    int row0 = int(fRow);
    int row1 = min(row0 + 1, height - 1);
    int col0 = int(fCol);
    int col1 = min(col0 + 1, width - 1);

    __shared__ float s_data[32][32];
    s_data[threadIdx.y][threadIdx.x] = imgIn[row * width + col];

    // Move __syncthreads() before the write to introduce a race
    __syncthreads();

    float top_left = s_data[min(row1 - row0 + threadIdx.y, 31)][min(col1 - col0 + threadIdx.x, 31)];
    float top_right = s_data[min(row1 - row0 + threadIdx.y, 31)][min(col1 - col0 + threadIdx.x + 1, 31)];
    float bottom_left = s_data[min(row1 - row0 + threadIdx.y + 1, 31)][min(col1 - col0 + threadIdx.x, 31)];
    float bottom_right = s_data[min(row1 - row0 + threadIdx.y + 1, 31)][min(col1 - col0 + threadIdx.x + 1, 31)];

    __syncthreads();

    float top = (1.0f - uCol) * top_left + uCol * top_right;
    float bottom = (1.0f - uCol) * bottom_left + uCol * bottom_right;
    float result = (1.0f - uRow) * top + uRow * bottom;

    imgIn[row * width + col] = result;
}
