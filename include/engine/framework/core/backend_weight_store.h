#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/load_progress.h"
#include "engine/framework/core/amx.h"
#include "engine/framework/core/module.h"
#include "engine/framework/debug/trace.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine::core {

class BackendWeightStore {
public:
    enum class UploadRetention { Discard, Retain };

    struct TensorPart {
        std::string name;
        std::vector<int64_t> shape;
    };

    BackendWeightStore(
        ggml_backend_t backend,
        BackendType backend_type,
        std::string name,
        size_t context_bytes,
        ggml_backend_buffer_type_t buffer_type = nullptr,
        UploadRetention retention = UploadRetention::Discard)
        : backend_(backend),
          backend_type_(backend_type),
          name_(std::move(name)),
          buffer_type_(buffer_type), retention_(retention) {
        if (backend_ == nullptr) {
            throw std::runtime_error(name_ + " backend is not initialized");
        }
        if (context_bytes == 0) {
            throw std::runtime_error(name_ + " context bytes must be non-zero");
        }
        ggml_init_params params{context_bytes, nullptr, true};
        ctx_.reset(ggml_init(params));
        if (ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize " + name_ + " weight context");
        }
    }

    BackendType backend_type() const { return backend_type_; }  // fork patch: AMX paths are CPU-only

    BackendWeightStore(const BackendWeightStore &) = delete;
    BackendWeightStore & operator=(const BackendWeightStore &) = delete;

    ~BackendWeightStore() {
        if (buffer_ != nullptr) {
            ggml_backend_buffer_free(buffer_);
        }
        if (amx_buffer_ != nullptr) {
            ggml_backend_buffer_free(amx_buffer_);
        }
    }

    TensorValue load_tensor(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type,
        std::initializer_list<int64_t> expected_shape) {
        return load_tensor(source, tensor_name, storage_type, std::vector<int64_t>(expected_shape));
    }

    TensorValue load_tensor(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type,
        const std::vector<int64_t> & expected_shape) {
        const auto shape = shape_from_dims(expected_shape);
        const auto resolved_type = type_for_storable_loaded_tensor(source, tensor_name, storage_type, shape);
        auto value = make_backend_tensor(shape, assets::ggml_type_for_tensor_storage(resolved_type));
        PendingUpload upload;
        upload.tensor = value.tensor;
        upload.source = &source;
        upload.name = std::string(tensor_name);
        upload.storage_type = resolved_type;
        upload.expected_shape = std::vector<int64_t>(expected_shape);
        upload.kind = PendingUploadKind::Tensor;
        pending_.push_back(std::move(upload));
        return value;
    }

    TensorValue load_tensor_as_shape(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type,
        const std::vector<int64_t> & expected_source_shape,
        const TensorShape & tensor_shape) {
        const auto resolved_type = type_for_storable_loaded_tensor(source, tensor_name, storage_type, tensor_shape);
        auto value = make_backend_tensor(tensor_shape, assets::ggml_type_for_tensor_storage(resolved_type));
        const auto data = require_tensor_as_shape(source, tensor_name, resolved_type, expected_source_shape, tensor_shape);
        append_upload(value.tensor, data.bytes);
        return value;
    }

    TensorValue load_f32_tensor(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        std::initializer_list<int64_t> expected_shape) {
        return load_f32_tensor(source, tensor_name, std::vector<int64_t>(expected_shape));
    }

    TensorValue load_f32_tensor(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        const std::vector<int64_t> & expected_shape) {
        const auto shape = shape_from_dims(expected_shape);
        auto value = make_backend_tensor(shape, GGML_TYPE_F32);
        PendingUpload upload;
        upload.tensor = value.tensor;
        upload.source = &source;
        upload.name = std::string(tensor_name);
        upload.storage_type = assets::TensorStorageType::F32;
        upload.expected_shape = std::vector<int64_t>(expected_shape);
        upload.kind = PendingUploadKind::F32;
        pending_.push_back(std::move(upload));
        return value;
    }

    TensorValue make_tensor(
        const TensorShape & shape,
        ggml_type type,
        const void * data,
        size_t bytes) {
        auto value = make_backend_tensor(shape, type);
        std::vector<std::byte> owned(bytes);
        std::memcpy(owned.data(), data, bytes);
        append_upload(value.tensor, std::move(owned));
        return value;
    }

    TensorValue make_f32(const TensorShape & shape, std::vector<float> values) {
        auto value = make_backend_tensor(shape, GGML_TYPE_F32);
        if (static_cast<int64_t>(values.size()) != shape.num_elements()) {
            throw std::runtime_error(name_ + " F32 tensor value count does not match shape");
        }
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        append_upload(value.tensor, std::move(bytes));
        return value;
    }

    // Concatenate along the leading source dimension; source must outlive upload().
    TensorValue load_tensor(
        const assets::TensorSource & source,
        const std::vector<TensorPart> & parts,
        assets::TensorStorageType storage_type) {
        if (parts.empty()) {
            throw std::runtime_error(name_ + " packed tensor requires at least one source");
        }
        auto dims = parts.front().shape;
        shape_from_dims(dims);
        dims.front() = 0;
        const auto resolved_type = assets::resolve_tensor_storage_type(source, parts.front().name, storage_type);
        const auto type = assets::ggml_type_for_tensor_storage(resolved_type);
        for (const auto & part : parts) {
            if (part.shape.size() != dims.size() || part.shape.front() <= 0 ||
                !std::equal(part.shape.begin() + 1, part.shape.end(), dims.begin() + 1)) {
                throw std::runtime_error(name_ + " packed tensor source shapes are incompatible: " + part.name);
            }
            if (source.require_metadata(part.name).shape != part.shape) {
                throw std::runtime_error(name_ + " packed tensor source shape mismatch: " + part.name);
            }
            if (assets::resolve_tensor_storage_type(source, part.name, storage_type) != resolved_type) {
                throw std::runtime_error(name_ + " packed tensor sources resolved to different storage types");
            }
            if (part.shape.back() % ggml_blck_size(type) != 0) {
                throw std::runtime_error(name_ + " packed tensor source is not block-aligned: " + part.name);
            }
            dims.front() += part.shape.front();
        }
        auto value = make_backend_tensor(shape_from_dims(dims), type);
        size_t offset = 0;
        for (const auto & part : parts) {
            int64_t ne[4] = {1, 1, 1, 1};
            for (size_t i = 0; i < part.shape.size(); ++i) {
                ne[i] = part.shape[part.shape.size() - 1 - i];
            }
            const size_t nb1 = ggml_row_size(type, ne[0]);
            auto * view = ggml_view_4d(ctx_.get(), value.tensor, ne[0], ne[1], ne[2], ne[3],
                                      nb1, nb1 * ne[1], nb1 * ne[1] * ne[2], offset);
            PendingUpload upload;
            upload.tensor = view;
            upload.source = &source;
            upload.name = part.name;
            upload.storage_type = resolved_type;
            upload.expected_shape = part.shape;
            upload.kind = PendingUploadKind::Tensor;
            pending_.push_back(std::move(upload));
            offset += ggml_nbytes(view);
        }
        return value;
    }

    // Repacked weights can use the same native storage policy as direct loads.
    assets::TensorStorageType backend_safe_loaded_storage_type(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type) const {
        if (storage_type != assets::TensorStorageType::Native) {
            return storage_type;
        }
        const auto native_type = assets::tensor_storage_type_for_dtype(source.require_metadata(tensor_name).dtype);
        if ((backend_type_ == BackendType::Vulkan || backend_type_ == BackendType::Metal) &&
            native_type == assets::TensorStorageType::BF16) {
            return assets::TensorStorageType::F16;
        }
        return native_type;
    }

    TensorValue make_from_f32(
        const TensorShape & shape,
        assets::TensorStorageType storage_type,
        std::vector<float> values) {
        const ggml_type type = type_for_storable_derived_tensor(shape, storage_type);
        auto value = make_backend_tensor(shape, type);
        if (static_cast<int64_t>(values.size()) != shape.num_elements()) {
            throw std::runtime_error(name_ + " derived tensor value count does not match shape");
        }
        append_upload(value.tensor, values_to_bytes(shape, type, values));
        return value;
    }

    // Pass only whole matmul weights. Shared embeddings, views and weights
    // read back by the host must retain their ordinary layout.
    using MatmulWeights = std::vector<ggml_tensor *>;

    void upload(const MatmulWeights & weights) {
        if (backend_type_ != BackendType::Cpu || buffer_type_ || weights.empty()) return upload();
        using Allocate = ggml_backend_buffer_t (*)(ggml_backend_t, ggml_context *, ggml_tensor * const *, size_t);
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_));
        auto allocate = reinterpret_cast<Allocate>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_alloc_matmul_weights"));
        if (!allocate) return upload();
        if (uploaded()) throw std::runtime_error(name_ + " weights were already uploaded");
        buffer_ = allocate(backend_, ctx_.get(), weights.data(), weights.size());
        upload_pending();
    }

    void upload() {
        if (buffer_ != nullptr) {
            throw std::runtime_error(name_ + " weights were already uploaded");
        }
        if (buffer_type_ == nullptr) {
            allocate_amx_weights();  // fork patch: AUDIOCPP_AMX_STORES (Q8_0 matrices into ggml's AMX buffer)
        }
        buffer_ = buffer_type_ != nullptr
            ? ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buffer_type_)
            : ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_);
        upload_pending();
    }

    // Retained recipes borrow TensorSource objects, which must outlive this store.
    // Release graph plans/captures and dependent views before releasing weights.
    bool uploaded() const noexcept { return buffer_ != nullptr; }

    void release_buffer() {
        if (retention_ != UploadRetention::Retain)
            throw std::logic_error(name_ + " buffer release requires retained upload recipes");
        ggml_backend_synchronize(backend_);
        for (auto * tensor = ggml_get_first_tensor(ctx_.get()); tensor;
             tensor = ggml_get_next_tensor(ctx_.get(), tensor)) {
            tensor->data = nullptr;
            tensor->buffer = nullptr;
            tensor->extra = nullptr;
        }
        if (buffer_) ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }

private:
    void upload_pending() {
        if (buffer_ == nullptr) {  // fork patch: an all-AMX store would land here; the timing logs below need a buffer
            throw std::runtime_error("failed to allocate " + name_ + " backend weight buffer");
        }
        ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // The header context is host RAM by construction; the buffer is where
        // the weights actually landed (device, or a host fallback), by name.
        debug::timing_log_context_reservation(name_, ctx_.get());
        debug::timing_log_scalar(
            name_ + ".buffer_mb",
            static_cast<double>(ggml_backend_buffer_get_size(buffer_)) / (1024.0 * 1024.0));
        debug::timing_log_scalar(name_ + ".buffer_name", std::string_view(ggml_backend_buffer_name(buffer_)));
        uint64_t pending_bytes = 0;
        for (const auto & upload : pending_) {
            pending_bytes += ggml_nbytes(upload.tensor);
        }
        engine::core::register_weight_bytes(pending_bytes);
        engine::core::emit_weight_upload_progress(name_);
        for (auto & upload : pending_) {
            if (upload.kind == PendingUploadKind::Tensor) {
                upload.source->set_backend_tensor(
                    upload.tensor,
                    upload.name,
                    upload.storage_type,
                    upload.expected_shape);
            } else if (upload.kind == PendingUploadKind::F32) {
                upload.source->set_backend_f32_tensor(upload.tensor, upload.name, upload.expected_shape);
            } else {
                upload_bytes(upload.tensor, upload.bytes);
                if (retention_ == UploadRetention::Discard) {
                    upload.bytes.clear();
                    upload.bytes.shrink_to_fit();
                }
            }
            // Per-tensor progress report (llama.cpp pace): the tensor reads and
            // backend copies below are the long pole of a model load, so each
            // finished tensor advances the uploaded-bytes curve.
            engine::core::add_uploaded_weight_bytes(ggml_nbytes(upload.tensor));
            engine::core::emit_weight_upload_progress(name_);
        }
        if (retention_ == UploadRetention::Discard) {
            pending_.clear();
            pending_.shrink_to_fit();
        }
    }

    // AMX (fork patch): Q8_0 matrices of the chosen stores go to ggml's AMX extra buffer type, so their MUL_MATs run on
    // AMX-INT8 tiles (same Q8_0 activation quantization as the default AVX512-VNNI path). ggml uses AMX only for weights
    // in that buffer. Only 2-D Q8_0 tensors with both dims divisible by 32 qualify (TILE_K and 2*TILE_N); such weights
    // must be consumed by MUL_MAT only: the buffer repacks them and has no get_tensor.
    // Which stores: AUDIOCPP_AMX_STORES=<store>[,<store>...] or "all" names them (as before); "0" or "none" turns the
    // buffer off; unset means the default stores below, where the CPU has AMX-INT8 (core/amx.h). AUDIOCPP_AMX=0 turns
    // it off as well. The defaults are the weights measured to gain: the encoders and decoders of GigaAM and Whisper,
    // the CosyVoice3 flow DiT and autoregressive decoder (its speech tokenizer runs once per voice and does not),
    // Supertonic (its Q8_0 pointwise convs in the flow and vocoder; F16/F32 packages have no Q8_0 tensors to move), and
    // the Qwen3-TTS talker with its code predictor (the linear layers of its speech decoder are 1 % of that decoder).
    static constexpr const char * kAmxDefaultStores =
        ",gigaam_asr.weights,crisperwhisper.weights,cosyvoice3.flow.dit.weights,cosyvoice3.ar.weights,"
        "supertonic.weights,qwen3_tts.talker.weights,";

    bool amx_enabled_for_store() const {
        if (backend_type_ != BackendType::Cpu || amx::switched_off()) {
            return false;
        }
        const amx::Switch sw = amx::env_switch("AUDIOCPP_AMX_STORES");
        if (sw == amx::Switch::Off) {
            return false;
        }
        if (sw == amx::Switch::Default) {
            // With --backend-impl optimized_v1 its own AMX tier runs these Q8_0 products from the plain buffer (faster
            // than this buffer on GigaAM and Whisper), so the default stores stay off there; a named list still applies.
            if (backend_ != nullptr && std::string_view(ggml_backend_get_impl(backend_)) == "optimized_v1") {
                return false;
            }
            return amx::int8_available() && std::string_view(kAmxDefaultStores).find("," + name_ + ",") != std::string_view::npos;
        }
        const std::string list = std::string(",") + std::getenv("AUDIOCPP_AMX_STORES") + ",";
        return list == ",all," || list.find("," + name_ + ",") != std::string::npos;
    }

    static ggml_backend_buffer_type_t amx_buffer_type() {
        // through the device registry, not ggml_backend_cpu_reg(): with GGML_BACKEND_DL the CPU backend is a loaded module
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto get_extra = reg == nullptr ? nullptr : reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        if (get_extra == nullptr) {
            return nullptr;
        }
        for (ggml_backend_buffer_type_t * buft = get_extra(dev); buft != nullptr && *buft != nullptr; ++buft) {
            if (std::string_view(ggml_backend_buft_name(*buft)) == "AMX") {
                return *buft;
            }
        }
        return nullptr;
    }

    // The [amx] line goes to the engine log when one is set up (--log, a log file, a C API callback), else to stderr;
    // the text is the same either way.
    static void amx_note(const std::string & line) {
        if (debug::log_enabled()) {
            debug::log_message(debug::LogLevel::Info, line);
        } else {
            std::fprintf(stderr, "%s\n", line.c_str());
        }
    }

    static bool amx_eligible(const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q8_0 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0 && t->ne[1] % 32 == 0;
    }

    void allocate_amx_weights() {
        if (!amx_enabled_for_store()) {
            return;
        }
        ggml_backend_buffer_type_t buft = amx_buffer_type();
        if (buft == nullptr) {
            // a build of ggml-cpu without AMX kernels; said only when the store was named explicitly
            if (amx::env_switch("AUDIOCPP_AMX_STORES") == amx::Switch::On) {
                amx_note("[amx] " + name_ + ": AMX buffer type not available, using the default buffer");
            }
            return;
        }
        const size_t align = ggml_backend_buft_get_alignment(buft);
        size_t total = 0;
        int count = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_.get(), t)) {
            if (t->data == nullptr && t->view_src == nullptr && amx_eligible(t)) {
                total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
                ++count;
            }
        }
        if (count == 0) {
            return;
        }
        amx_buffer_ = ggml_backend_buft_alloc_buffer(buft, total);
        if (amx_buffer_ == nullptr) {
            throw std::runtime_error("failed to allocate " + name_ + " AMX weight buffer");
        }
        ggml_backend_buffer_set_usage(amx_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tallocr talloc = ggml_tallocr_new(amx_buffer_);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_.get(), t)) {
            if (t->data == nullptr && t->view_src == nullptr && amx_eligible(t)) {
                if (ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("failed to place " + name_ + " tensor in the AMX buffer");
                }
            }
        }
        char line[256];
        std::snprintf(line, sizeof(line), "[amx] %s: %d Q8_0 tensors, %.1f MiB in the AMX buffer", name_.c_str(), count,
                      total / 1048576.0);
        amx_note(line);
    }

    bool all_tensors_allocated() const {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_.get(), t)) {
            if (t->data == nullptr && t->view_src == nullptr) {
                return false;
            }
        }
        return true;
    }

    struct GgmlContextDeleter {
        void operator()(ggml_context * ctx) const noexcept {
            if (ctx != nullptr) {
                ggml_free(ctx);
            }
        }
    };

    enum class PendingUploadKind {
        Tensor,
        F32,
        Bytes,
    };

    struct PendingUpload {
        ggml_tensor * tensor = nullptr;
        const assets::TensorSource * source = nullptr;
        std::string name;
        assets::TensorStorageType storage_type = assets::TensorStorageType::F32;
        std::vector<int64_t> expected_shape;
        PendingUploadKind kind = PendingUploadKind::Bytes;
        std::vector<std::byte> bytes;
    };

    static TensorShape shape_from_dims(const std::vector<int64_t> & dims) {
        if (dims.size() == 0 || dims.size() > kMaxTensorRank) {
            throw std::runtime_error("weight tensor rank must be between 1 and 4");
        }
        auto it = dims.begin();
        switch (dims.size()) {
            case 1:
                return TensorShape::from_dims({*it});
            case 2: {
                const int64_t d0 = *it++;
                return TensorShape::from_dims({d0, *it});
            }
            case 3: {
                const int64_t d0 = *it++;
                const int64_t d1 = *it++;
                return TensorShape::from_dims({d0, d1, *it});
            }
            case 4: {
                const int64_t d0 = *it++;
                const int64_t d1 = *it++;
                const int64_t d2 = *it++;
                return TensorShape::from_dims({d0, d1, d2, *it});
            }
        }
        throw std::runtime_error("weight tensor rank is unsupported");
    }

    ggml_type type_for_derived_storage(assets::TensorStorageType storage_type) const {
        if (storage_type == assets::TensorStorageType::Native) {
            return GGML_TYPE_F32;
        }
        return assets::ggml_type_for_tensor_storage(storage_type);
    }

    assets::TensorStorageType type_for_storable_loaded_tensor(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type,
        const TensorShape & shape) const {
        const auto resolved_type = backend_safe_loaded_storage_type(source, tensor_name, storage_type);
        const ggml_type type = assets::ggml_type_for_tensor_storage(resolved_type);
        if (!ggml_is_quantized(type)) {
            return resolved_type;
        }
        // A GGUF may store a source matrix in quantized form even when a model
        // reshapes it into a convolution kernel. Quantized GGML rows cannot end
        // in a non-block-sized dimension (for example a 1-wide Conv1D kernel),
        // so decode such native tensors to F32 for the reshaped backend weight.
        if (shape.rank < 2 || shape.last_dim() % ggml_blck_size(type) != 0) {
            return assets::TensorStorageType::F32;
        }
        return resolved_type;
    }

    ggml_type type_for_storable_derived_tensor(
        const TensorShape & shape,
        assets::TensorStorageType storage_type) const {
        const ggml_type type = type_for_derived_storage(storage_type);
        if (!ggml_is_quantized(type)) {
            return type;
        }
        // GGML quantized tensors are row-block encoded; small conv kernels and 1-D tensors
        // cannot be represented in Q8_0 layout, so derived F32 weights keep exact storage.
        if (shape.rank < 2 || shape.last_dim() % ggml_blck_size(type) != 0) {
            return GGML_TYPE_F32;
        }
        return type;
    }

    assets::TensorData require_tensor_as_shape(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        assets::TensorStorageType storage_type,
        const std::vector<int64_t> & source_shape,
        const TensorShape & tensor_shape) const {
        if (source_shape.empty() || source_shape.size() > kMaxTensorRank) {
            throw std::runtime_error(name_ + " source tensor rank must be between 1 and 4");
        }
        if (tensor_shape.rank == 1) {
            if (source_shape.size() == 1) {
                return source.require_tensor_as_shape(
                    tensor_name, storage_type, {source_shape[0]}, {tensor_shape.dims[0]});
            }
        } else if (tensor_shape.rank == 2) {
            if (source_shape.size() == 2) {
                return source.require_tensor_as_shape(
                    tensor_name,
                    storage_type,
                    {source_shape[0], source_shape[1]},
                    {tensor_shape.dims[0], tensor_shape.dims[1]});
            }
            if (source_shape.size() == 3) {
                return source.require_tensor_as_shape(
                    tensor_name,
                    storage_type,
                    {source_shape[0], source_shape[1], source_shape[2]},
                    {tensor_shape.dims[0], tensor_shape.dims[1]});
            }
        } else if (tensor_shape.rank == 3) {
            if (source_shape.size() == 2) {
                return source.require_tensor_as_shape(
                    tensor_name,
                    storage_type,
                    {source_shape[0], source_shape[1]},
                    {tensor_shape.dims[0], tensor_shape.dims[1], tensor_shape.dims[2]});
            }
            if (source_shape.size() == 3) {
                return source.require_tensor_as_shape(
                    tensor_name,
                    storage_type,
                    {source_shape[0], source_shape[1], source_shape[2]},
                    {tensor_shape.dims[0], tensor_shape.dims[1], tensor_shape.dims[2]});
            }
        } else if (tensor_shape.rank == 4) {
            if (source_shape.size() == 4) {
                return source.require_tensor_as_shape(
                    tensor_name,
                    storage_type,
                    {source_shape[0], source_shape[1], source_shape[2], source_shape[3]},
                    {tensor_shape.dims[0], tensor_shape.dims[1], tensor_shape.dims[2], tensor_shape.dims[3]});
            }
        }
        throw std::runtime_error(name_ + " unsupported tensor reshape rank");
    }

    std::vector<std::byte> values_to_bytes(
        const TensorShape & shape,
        ggml_type type,
        const std::vector<float> & values) const {
        if (type == GGML_TYPE_F32) {
            std::vector<std::byte> bytes(values.size() * sizeof(float));
            std::memcpy(bytes.data(), values.data(), bytes.size());
            return bytes;
        }
        if (type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> converted(values.size());
            ggml_fp32_to_fp16_row(values.data(), converted.data(), static_cast<int64_t>(values.size()));
            std::vector<std::byte> bytes(converted.size() * sizeof(ggml_fp16_t));
            std::memcpy(bytes.data(), converted.data(), bytes.size());
            return bytes;
        }
        if (type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> converted(values.size());
            ggml_fp32_to_bf16_row(values.data(), converted.data(), static_cast<int64_t>(values.size()));
            std::vector<std::byte> bytes(converted.size() * sizeof(ggml_bf16_t));
            std::memcpy(bytes.data(), converted.data(), bytes.size());
            return bytes;
        }
        if (!ggml_is_quantized(type)) {
            throw std::runtime_error(name_ + " unsupported derived tensor storage type");
        }
        if (ggml_quantize_requires_imatrix(type)) {
            throw std::runtime_error(name_ + " derived tensor storage type requires an importance matrix");
        }
        if (shape.rank < 2) {
            throw std::runtime_error(name_ + " cannot quantize rank-1 derived tensor");
        }
        const int64_t elements_per_row = shape.last_dim();
        if (elements_per_row % ggml_blck_size(type) != 0) {
            throw std::runtime_error(name_ + " derived tensor row size is not divisible by quant block size");
        }
        const int64_t rows = shape.prefix_elements();
        std::vector<std::byte> bytes(static_cast<size_t>(rows) * ggml_row_size(type, elements_per_row));
        const size_t written = ggml_quantize_chunk(
            type,
            values.data(),
            bytes.data(),
            0,
            rows,
            elements_per_row,
            nullptr);
        if (written != bytes.size()) {
            throw std::runtime_error(name_ + " derived quantized tensor byte size mismatch");
        }
        return bytes;
    }

    TensorValue make_backend_tensor(const TensorShape & shape, ggml_type type) {
        if (buffer_ != nullptr) {
            throw std::runtime_error(name_ + " cannot add weights after upload");
        }
        const auto dims = to_ggml_dims(shape);
        auto * tensor = ggml_new_tensor(ctx_.get(), type, static_cast<int>(shape.rank), dims.data());
        if (tensor == nullptr) {
            throw std::runtime_error("failed to create " + name_ + " weight tensor");
        }
        return wrap_tensor(tensor, shape, type);
    }

    void append_upload(ggml_tensor * tensor, std::vector<std::byte> bytes) {
        if (tensor == nullptr) {
            throw std::runtime_error(name_ + " cannot upload a null tensor");
        }
        if (bytes.size() != ggml_nbytes(tensor)) {
            throw std::runtime_error(name_ + " tensor byte size mismatch");
        }
        PendingUpload upload;
        upload.tensor = tensor;
        upload.kind = PendingUploadKind::Bytes;
        upload.bytes = std::move(bytes);
        pending_.push_back(std::move(upload));
    }

    void upload_bytes(ggml_tensor * tensor, const std::vector<std::byte> & bytes) const {
        if (tensor == nullptr) {
            throw std::runtime_error(name_ + " cannot upload a null tensor");
        }
        if (bytes.size() != ggml_nbytes(tensor)) {
            throw std::runtime_error(name_ + " tensor byte size mismatch");
        }
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    }

    ggml_backend_t backend_ = nullptr;
    BackendType backend_type_ = BackendType::Cpu;
    std::string name_;
    ggml_backend_buffer_type_t buffer_type_ = nullptr;
    UploadRetention retention_;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_backend_buffer_t amx_buffer_ = nullptr;
    std::vector<PendingUpload> pending_;
};

}  // namespace engine::core
