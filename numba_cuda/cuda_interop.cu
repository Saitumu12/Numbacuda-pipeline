#include <Python.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace {

__global__ void vector_add_kernel(
    const float* a,
    const float* b,
    float* result,
    int n)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {
        result[index] = a[index] + b[index];
    }
}

bool load_python_sequence(PyObject* sequence, std::vector<float>& output, const char* name)
{
    if (!PySequence_Check(sequence)) {
        PyErr_Format(PyExc_TypeError, "%s must be a sequence of floats", name);
        return false;
    }

    const Py_ssize_t size = PySequence_Size(sequence);
    if (size < 0) {
        return false;
    }

    output.resize(static_cast<std::size_t>(size));
    for (Py_ssize_t index = 0; index < size; ++index) {
        PyObject* item = PySequence_GetItem(sequence, index);
        if (item == nullptr) {
            return false;
        }

        const double value = PyFloat_AsDouble(item);
        Py_DECREF(item);

        if (PyErr_Occurred()) {
            return false;
        }

        output[static_cast<std::size_t>(index)] = static_cast<float>(value);
    }

    return true;
}

bool set_cuda_error(cudaError_t status, const char* action)
{
    if (status == cudaSuccess) {
        return true;
    }

    PyErr_Format(PyExc_RuntimeError, "%s failed: %s", action, cudaGetErrorString(status));
    return false;
}

}  // namespace

static PyObject* py_vector_add(PyObject*, PyObject* args)
{
    PyObject* left_obj = nullptr;
    PyObject* right_obj = nullptr;
    int requested_size = -1;

    if (!PyArg_ParseTuple(args, "OO|i", &left_obj, &right_obj, &requested_size)) {
        return nullptr;
    }

    std::vector<float> host_left;
    std::vector<float> host_right;
    if (!load_python_sequence(left_obj, host_left, "left") ||
        !load_python_sequence(right_obj, host_right, "right")) {
        return nullptr;
    }

    if (host_left.size() != host_right.size()) {
        PyErr_SetString(PyExc_ValueError, "left and right must have the same length");
        return nullptr;
    }

    if (requested_size >= 0 &&
        static_cast<std::size_t>(requested_size) != host_left.size()) {
        PyErr_SetString(PyExc_ValueError, "requested size does not match input lengths");
        return nullptr;
    }

    if (host_left.empty()) {
        return PyList_New(0);
    }

    float* device_left = nullptr;
    float* device_right = nullptr;
    float* device_result = nullptr;
    const std::size_t bytes = host_left.size() * sizeof(float);

    auto cleanup = [&]() {
        if (device_left != nullptr) {
            cudaFree(device_left);
        }
        if (device_right != nullptr) {
            cudaFree(device_right);
        }
        if (device_result != nullptr) {
            cudaFree(device_result);
        }
    };

    if (!set_cuda_error(cudaMalloc(&device_left, bytes), "cudaMalloc(left)") ||
        !set_cuda_error(cudaMalloc(&device_right, bytes), "cudaMalloc(right)") ||
        !set_cuda_error(cudaMalloc(&device_result, bytes), "cudaMalloc(result)")) {
        cleanup();
        return nullptr;
    }

    if (!set_cuda_error(cudaMemcpy(device_left, host_left.data(), bytes, cudaMemcpyHostToDevice),
                        "cudaMemcpy(left)") ||
        !set_cuda_error(cudaMemcpy(device_right, host_right.data(), bytes, cudaMemcpyHostToDevice),
                        "cudaMemcpy(right)")) {
        cleanup();
        return nullptr;
    }

    const int count = static_cast<int>(host_left.size());
    const int threads_per_block = 256;
    const int blocks = (count + threads_per_block - 1) / threads_per_block;

    vector_add_kernel<<<blocks, threads_per_block>>>(device_left, device_right, device_result, count);

    if (!set_cuda_error(cudaGetLastError(), "kernel launch") ||
        !set_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
        cleanup();
        return nullptr;
    }

    std::vector<float> host_result(host_left.size());
    if (!set_cuda_error(cudaMemcpy(host_result.data(),
                                   device_result,
                                   bytes,
                                   cudaMemcpyDeviceToHost),
                        "cudaMemcpy(result)")) {
        cleanup();
        return nullptr;
    }

    cleanup();

    PyObject* result = PyList_New(static_cast<Py_ssize_t>(host_result.size()));
    if (result == nullptr) {
        return nullptr;
    }

    for (Py_ssize_t index = 0; index < static_cast<Py_ssize_t>(host_result.size()); ++index) {
        PyObject* value = PyFloat_FromDouble(host_result[static_cast<std::size_t>(index)]);
        if (value == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }

        if (PyList_SetItem(result, index, value) != 0) {
            Py_DECREF(value);
            Py_DECREF(result);
            return nullptr;
        }
    }

    return result;
}

static PyMethodDef CudaInteropMethods[] = {
    {"vector_add", py_vector_add, METH_VARARGS, "Add two vectors on the GPU."},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef cuda_interop_module = {
    PyModuleDef_HEAD_INIT,
    "cuda_interop",
    "CUDA interop module for numba-cuda.",
    -1,
    CudaInteropMethods,
};

PyMODINIT_FUNC PyInit_cuda_interop(void)
{
    return PyModule_Create(&cuda_interop_module);
}
