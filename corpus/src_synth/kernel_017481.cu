// task: Project N 3D points onto a 2D image plane using camera matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to N 3D points, img_width: width of the image plane, img_height: height of the image plane, camera_matrix: pointer to a 4x4 camera matrix
// bounds: points are in world coordinates, camera_matrix is valid and invertible
// launch: N <= gridDim.x * blockDim.x
extern "C" __global__ void kernel_entry(float* points, int N, int img_width, int img_height, float* camera_matrix) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    float hom_x = camera_matrix[0] * x + camera_matrix[1] * y + camera_matrix[2] * z + camera_matrix[3];
    float hom_y = camera_matrix[4] * x + camera_matrix[5] * y + camera_matrix[6] * z + camera_matrix[7];
    float hom_z = camera_matrix[8] * x + camera_matrix[9] * y + camera_matrix[10] * z + camera_matrix[11];

    if (hom_z == 0.0f) return;

    int img_x = static_cast<int>(hom_x / hom_z);
    int img_y = static_cast<int>(hom_y / hom_z);

    // Bounds check
    if (img_x >= 0 && img_x < img_width && img_y >= 0 && img_y < img_height) {
        // Project point to image plane and store result
        // Assuming image is stored in shared memory or global memory for output
        extern __shared__ int shared_image[];
        shared_image[img_y * img_width + img_x] = static_cast<int>(idx);
    }
}
