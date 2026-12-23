#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "gemm/gemm.h"
#include "gemm/kernel_registry.h"
#include "reference/cublas_gemm.h"

namespace {

struct Shape {
    int m;
    int n;
    int k;
};

struct Options {
    std::vector<std::string> kernel_names;
    std::string shapes_path;
    std::string output_path;
    int warmup = 5;
    int iterations = 20;
    bool run_kernel = true;
    bool run_cublas = true;
    bool append_output = false;
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program
              << " --list-kernels\n       " << program
              << " [--kernel NAME ...] [--shapes FILE | --m M --n N --k K] [--output FILE]"
                 " [--warmup N] [--iterations N] [--no-cublas | --cublas-only] [--append]\n";
}

void list_kernels() {
    for (bool mainline : {true, false}) {
        std::cout << (mainline ? "Mainline kernels (recommended)\n"
                               : "\nSweep and fixed configurations\n");
        for (const auto& kernel : gemm::available_kernels()) {
            // Public version names have one separator, e.g. v000_naive and v007_F.
            if ((std::count(kernel.name.begin(), kernel.name.end(), '_') == 1) == mainline) {
                std::cout << "  " << std::left << std::setw(34) << kernel.name
                          << kernel.description << '\n';
            }
        }
    }
}

Options parse_options(int argc, char** argv, std::vector<Shape>& inline_shapes) {
    Options options;
    int m = 0;
    int n = 0;
    int k = 0;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto value = [&](const char* option) -> std::string {
            if (++index >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + option);
            }
            return argv[index];
        };
        if (argument == "--list-kernels") {
            list_kernels();
            std::exit(0);
        } else if (argument == "--kernel") {
            options.kernel_names.push_back(value("--kernel"));
        } else if (argument == "--shapes") {
            options.shapes_path = value("--shapes");
        } else if (argument == "--output") {
            options.output_path = value("--output");
        } else if (argument == "--warmup") {
            options.warmup = std::stoi(value("--warmup"));
        } else if (argument == "--iterations") {
            options.iterations = std::stoi(value("--iterations"));
        } else if (argument == "--m") {
            m = std::stoi(value("--m"));
        } else if (argument == "--n") {
            n = std::stoi(value("--n"));
        } else if (argument == "--k") {
            k = std::stoi(value("--k"));
        } else if (argument == "--no-cublas") {
            options.run_cublas = false;
        } else if (argument == "--cublas-only") {
            options.run_kernel = false;
            options.run_cublas = true;
        } else if (argument == "--append") {
            options.append_output = true;
        } else if (argument == "--help" || argument == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + argument);
        }
    }

    if (options.warmup < 0 || options.iterations <= 0) {
        throw std::runtime_error("warmup must be >= 0 and iterations must be > 0");
    }
    if (!options.run_kernel && !options.run_cublas) {
        throw std::runtime_error("At least one implementation must be enabled");
    }
    if (m != 0 || n != 0 || k != 0) {
        if (m <= 0 || n <= 0 || k <= 0 || !options.shapes_path.empty()) {
            throw std::runtime_error("Specify either a complete --m/--n/--k triple or --shapes");
        }
        inline_shapes.push_back({m, n, k});
    }
    if (inline_shapes.empty() && options.shapes_path.empty()) {
        throw std::runtime_error("No shape specified; use --shapes or --m/--n/--k");
    }
    if (options.kernel_names.empty()) {
        options.kernel_names.emplace_back("v000_naive");
    }
    for (const auto& name : options.kernel_names) {
        if (gemm::find_kernel(name) == nullptr) {
            throw std::runtime_error("Unknown kernel: " + name);
        }
    }
    if (options.output_path.empty()) {
        if (options.kernel_names.size() > 1) {
            throw std::runtime_error("Use --output when comparing multiple kernels");
        }
        options.output_path = "results/raw/" + options.kernel_names.front() + ".csv";
    }
    return options;
}

std::vector<Shape> read_shapes(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open shapes file: " + path);
    }
    std::vector<Shape> shapes;
    std::string line;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream parser(line);
        Shape shape{};
        if (!(parser >> shape.m >> shape.n >> shape.k) || shape.m <= 0 || shape.n <= 0 || shape.k <= 0) {
            throw std::runtime_error("Invalid shape at " + path + ":" + std::to_string(line_number));
        }
        shapes.push_back(shape);
    }
    if (shapes.empty()) {
        throw std::runtime_error("Shapes file is empty: " + path);
    }
    return shapes;
}

std::string csv_quote(const std::string& value) {
    std::string escaped = value;
    size_t position = 0;
    while ((position = escaped.find('"', position)) != std::string::npos) {
        escaped.insert(position, 1, '"');
        position += 2;
    }
    return '"' + escaped + '"';
}

std::string utc_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &time);
#else
    gmtime_r(&time, &utc);
#endif
    std::ostringstream output;
    output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

template <typename Launcher>
float time_operation(Launcher&& launcher, int warmup, int iterations) {
    for (int index = 0; index < warmup; ++index) {
        launcher();
    }
    check_cuda(cudaDeviceSynchronize(), "warmup synchronization");

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");
    check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
    for (int index = 0; index < iterations; ++index) {
        launcher();
    }
    check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    float elapsed_ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    return elapsed_ms / static_cast<float>(iterations);
}

void write_row(std::ofstream& output,
               const std::string& timestamp,
               const std::string& gpu_name,
               int runtime_version,
               int driver_version,
               const std::string& implementation,
               const Shape& shape,
               int warmup,
               int iterations,
               float milliseconds) {
    const double operations = 2.0 * shape.m * static_cast<double>(shape.n) * shape.k;
    if (!(milliseconds > 0.0F)) {
        throw std::runtime_error("Invalid CUDA event duration");
    }
    const double tflops = operations / (milliseconds * 1.0e9);
    output << timestamp << ',' << csv_quote(gpu_name) << ',' << runtime_version << ',' << driver_version
           << ',' << implementation << ",fp32,row_major," << shape.m << ',' << shape.n << ',' << shape.k
           << ',' << warmup << ',' << iterations << ',' << std::setprecision(9) << milliseconds
           << ',' << tflops << '\n';
    output.flush();
    std::cout << std::setw(12) << implementation << "  M=" << shape.m << " N=" << shape.n
              << " K=" << shape.k << "  " << milliseconds << " ms  " << tflops << " TFLOP/s\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<Shape> shapes;
        const Options options = parse_options(argc, argv, shapes);
        if (!options.shapes_path.empty()) {
            shapes = read_shapes(options.shapes_path);
        }

        int device = 0;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        int runtime_version = 0;
        int driver_version = 0;
        check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
        check_cuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");

        const std::filesystem::path output_path(options.output_path);
        if (output_path.has_parent_path()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        const bool output_exists = std::filesystem::exists(output_path);
        const bool write_header = !options.append_output || !output_exists ||
                                  (output_exists && std::filesystem::file_size(output_path) == 0);
        const auto output_mode = options.append_output ? std::ios::app : std::ios::trunc;
        std::ofstream output(output_path, output_mode);
        if (!output) {
            throw std::runtime_error("Cannot open output file: " + options.output_path);
        }
        output.exceptions(std::ios::badbit | std::ios::failbit);
        if (write_header) {
            output << "timestamp_utc,gpu_name,cuda_runtime,cuda_driver,implementation,dtype,layout,"
                      "m,n,k,warmup,iterations,avg_ms,tflops\n";
        }

        cublasHandle_t cublas = nullptr;
        if (options.run_cublas) {
            check_cublas(cublasCreate(&cublas), "cublasCreate");
        }

        std::mt19937 generator(2026);
        std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
        for (const Shape& shape : shapes) {
            const size_t a_elements = static_cast<size_t>(shape.m) * shape.k;
            const size_t b_elements = static_cast<size_t>(shape.k) * shape.n;
            const size_t c_elements = static_cast<size_t>(shape.m) * shape.n;
            std::vector<float> host_a(a_elements);
            std::vector<float> host_b(b_elements);
            std::generate(host_a.begin(), host_a.end(), [&] { return distribution(generator); });
            std::generate(host_b.begin(), host_b.end(), [&] { return distribution(generator); });

            float* device_a = nullptr;
            float* device_b = nullptr;
            float* device_c = nullptr;
            check_cuda(cudaMalloc(&device_a, a_elements * sizeof(float)), "cudaMalloc(A)");
            check_cuda(cudaMalloc(&device_b, b_elements * sizeof(float)), "cudaMalloc(B)");
            check_cuda(cudaMalloc(&device_c, c_elements * sizeof(float)), "cudaMalloc(C)");
            check_cuda(cudaMemcpy(device_a, host_a.data(), a_elements * sizeof(float), cudaMemcpyHostToDevice), "copy A");
            check_cuda(cudaMemcpy(device_b, host_b.data(), b_elements * sizeof(float), cudaMemcpyHostToDevice), "copy B");
            check_cuda(cudaMemset(device_c, 0, c_elements * sizeof(float)), "clear C");

            gemm::GemmParams params{shape.m, shape.n, shape.k, 1.0F, 0.0F,
                                    device_a, device_b, device_c,
                                    shape.k, shape.n, shape.n, nullptr};
            const std::string timestamp = utc_timestamp();
            // Time implementations back to back on the same inputs. beta is always zero.
            for (const auto& name : options.kernel_names) {
                if (!options.run_kernel) {
                    break;
                }
                const std::string launch_operation = "launch " + name;
                const float kernel_ms = time_operation(
                    [&] { check_cuda(gemm::launch(name, params), launch_operation.c_str()); },
                    options.warmup, options.iterations);
                write_row(output, timestamp, properties.name, runtime_version, driver_version,
                          name, shape, options.warmup, options.iterations, kernel_ms);
            }

            if (options.run_cublas) {
                const float cublas_ms = time_operation(
                    [&] { check_cublas(gemm::reference::cublas_gemm(cublas, params), "cublasSgemm"); },
                    options.warmup, options.iterations);
                write_row(output, timestamp, properties.name, runtime_version, driver_version,
                          "cublas", shape, options.warmup, options.iterations, cublas_ms);
            }

            check_cuda(cudaFree(device_a), "cudaFree(A)");
            check_cuda(cudaFree(device_b), "cudaFree(B)");
            check_cuda(cudaFree(device_c), "cudaFree(C)");
        }

        if (cublas != nullptr) {
            check_cublas(cublasDestroy(cublas), "cublasDestroy");
        }
        std::cout << "Raw results written to " << options.output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark error: " << error.what() << '\n';
        print_usage(argv[0]);
        return 1;
    }
}
