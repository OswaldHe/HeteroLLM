/**
 * @file data.h
 * @brief Pipeline data types (Table II) with element types, semantic roles,
 *        location tracking and explicit data movement (move / copy).
 *
 * Data objects may share the same representation but encode distinct meanings
 * (e.g. Memory<float> and MemoryIndex<float> are both float matrices), so each
 * role is a distinct C++ type and cannot be used interchangeably. Every object
 * carries a residency set: the locations holding a valid copy. Outputs inherit
 * the producer's placement; `move` migrates data and frees the source copy,
 * `copy` replicates it for reuse.
 */
#ifndef HETEROLLM_DATA_H_
#define HETEROLLM_DATA_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "device.h"
#include "errors.h"
#include "location.h"

namespace heterollm {

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

/// Storage-only reduced precision types (kernels convert as they need).
struct f16_t { uint16_t bits; };
struct bf16_t { uint16_t bits; };
struct f8e4m3_t { uint8_t bits; };

enum class DType : uint8_t { F64, F32, F16, BF16, F8, I64, I32, I16, I8, U64, U32, U16, U8 };

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::F64: case DType::I64: case DType::U64: return 8;
        case DType::F32: case DType::I32: case DType::U32: return 4;
        case DType::F16: case DType::BF16: case DType::I16: case DType::U16: return 2;
        case DType::F8: case DType::I8: case DType::U8: return 1;
    }
    return 0;
}

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::F64: return "f64"; case DType::F32: return "f32"; case DType::F16: return "f16";
        case DType::BF16: return "bf16"; case DType::F8: return "f8"; case DType::I64: return "i64";
        case DType::I32: return "i32"; case DType::I16: return "i16"; case DType::I8: return "i8";
        case DType::U64: return "u64"; case DType::U32: return "u32"; case DType::U16: return "u16";
        case DType::U8: return "u8";
    }
    return "?";
}

template <typename T> struct dtype_traits { static constexpr bool supported = false; };
#define HETEROLLM_DTYPE(T, D) \
    template <> struct dtype_traits<T> { static constexpr bool supported = true; static constexpr DType value = D; }
HETEROLLM_DTYPE(double, DType::F64);
HETEROLLM_DTYPE(float, DType::F32);
HETEROLLM_DTYPE(f16_t, DType::F16);
HETEROLLM_DTYPE(bf16_t, DType::BF16);
HETEROLLM_DTYPE(f8e4m3_t, DType::F8);
HETEROLLM_DTYPE(int64_t, DType::I64);
HETEROLLM_DTYPE(int32_t, DType::I32);
HETEROLLM_DTYPE(int16_t, DType::I16);
HETEROLLM_DTYPE(int8_t, DType::I8);
HETEROLLM_DTYPE(uint64_t, DType::U64);
HETEROLLM_DTYPE(uint32_t, DType::U32);
HETEROLLM_DTYPE(uint16_t, DType::U16);
HETEROLLM_DTYPE(uint8_t, DType::U8);
#undef HETEROLLM_DTYPE

template <typename T> constexpr DType dtype_of() {
    static_assert(dtype_traits<T>::supported, "unsupported element type for HeteroLLM data");
    return dtype_traits<T>::value;
}

// ---------------------------------------------------------------------------
// Semantic roles
// ---------------------------------------------------------------------------

enum class DataRole : uint8_t { MEMORY, MEMORY_INDEX, INPUT_QUERY, SCORE, RET_INDEX, RET_MEMORY, OUTPUT, CUSTOM, NONE };

inline const char* role_name(DataRole r) {
    switch (r) {
        case DataRole::MEMORY: return "memory";
        case DataRole::MEMORY_INDEX: return "memory_index";
        case DataRole::INPUT_QUERY: return "input_query";
        case DataRole::SCORE: return "score";
        case DataRole::RET_INDEX: return "ret_index";
        case DataRole::RET_MEMORY: return "ret_memory";
        case DataRole::OUTPUT: return "output";
        case DataRole::CUSTOM: return "custom";
        case DataRole::NONE: return "none";
    }
    return "?";
}

/// Roles that bootstrap a pipeline and may therefore be supplied externally.
constexpr bool is_bootstrap_role(DataRole r) { return r == DataRole::MEMORY || r == DataRole::INPUT_QUERY; }

// ---------------------------------------------------------------------------
// DataBase: fields + residency
// ---------------------------------------------------------------------------

inline uint8_t loc_bit(Location l) { return static_cast<uint8_t>(1u << static_cast<unsigned>(l)); }

struct Field {
    std::string name;
    DType dtype;
    std::vector<size_t> shape;
    std::shared_ptr<DeviceBuffer> replicas[3];
    /// A released small replica per location, reused by the next allocation of the
    /// same size there (per-call data that moves between devices every forward).
    std::shared_ptr<DeviceBuffer> spares[3];

    size_t numel() const {
        return shape.empty() ? 0 : std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
    }
    size_t bytes() const { return numel() * dtype_size(dtype); }
};

class DataBase {
public:
    DataBase() = default;
    virtual ~DataBase() = default;
    DataBase(const DataBase&) = delete;
    DataBase& operator=(const DataBase&) = delete;
    DataBase(DataBase&&) = default;
    DataBase& operator=(DataBase&&) = default;

    virtual DataRole role() const = 0;
    virtual std::string type_name() const = 0;
    /// Data-dependent structural checks; throw FormatError on violation.
    virtual void check_format() const {}

    // ---- fields -----------------------------------------------------------
    size_t num_fields() const { return fields_.size(); }
    const Field& field(size_t i) const { return fields_.at(i); }
    size_t field_index(const std::string& name) const {
        for (size_t i = 0; i < fields_.size(); ++i)
            if (fields_[i].name == name) return i;
        throw TypeError(type_name() + " has no field '" + name + "'");
    }
    size_t bytes() const {
        size_t b = 0;
        for (auto& f : fields_) b += f.bytes();
        return b;
    }

    // ---- location ---------------------------------------------------------
    /// Location of the most recent producer / placement.
    Location location() const { return home_; }
    bool resident_on(Location l) const { return residency_ & loc_bit(l); }
    std::vector<Location> residency() const {
        std::vector<Location> out;
        for (Location l : kAllLocations)
            if (resident_on(l)) out.push_back(l);
        return out;
    }

    /// DT.move(src, dst): migrate the data and release the source copy.
    void move(Location src, Location dst, const std::string& tag = "") {
        transfer_(src, dst, tag);
        release(src);
        home_ = dst;
    }
    /// DT.copy(src, dst): replicate the data, keeping the source copy. With `fields`,
    /// only those fields (bit i = field i) are replicated; the others hold no buffer on dst.
    void copy(Location src, Location dst, const std::string& tag = "", uint64_t fields = ~uint64_t(0)) {
        transfer_(src, dst, tag, fields);
    }
    /// Bytes of the fields in `mask`.
    size_t bytes_of(uint64_t mask) const {
        size_t b = 0;
        for (size_t i = 0; i < fields_.size(); ++i)
            if (i >= 64 || ((mask >> i) & 1u)) b += fields_[i].bytes();
        return b;
    }

    /// Drop the copy on `l`. Large buffers are freed; buffers up to kSpareBytes
    /// stay allocated as the location's spare, so data that moves between devices
    /// on every call (queries, ids) does not allocate (on the board: XRT p2p
    /// buffers registered with the GPU) per call.
    void release(Location l) {
        residency_ &= static_cast<uint8_t>(~loc_bit(l));
        for (auto& f : fields_) {
            auto& r = f.replicas[static_cast<size_t>(l)];
            if (r && r->bytes() <= kSpareBytes) f.spares[static_cast<size_t>(l)] = std::move(r);
            r.reset();
        }
    }
    static constexpr size_t kSpareBytes = size_t(16) << 20;

    /// Make the data resident on exactly the locations in `want`, copying from
    /// an existing replica where needed (used when the runtime switches plans).
    void ensure_residency(const std::vector<Location>& want, const std::string& tag = "") {
        uint8_t mask = 0;
        for (Location l : want) mask |= loc_bit(l);
        if (!residency_) return;  // nothing to migrate yet
        Location src = first_resident_();
        for (Location l : want)
            if (!resident_on(l)) transfer_(src, l, tag);
        for (Location l : kAllLocations)
            if (resident_on(l) && !(mask & loc_bit(l))) release(l);
        home_ = want.empty() ? home_ : want.front();
    }

    /// Mark the object as being produced on `l`: other copies become stale.
    void bind(Location l) {
        for (Location o : kAllLocations)
            if (o != l) release(o);
        residency_ = loc_bit(l);
        home_ = l;
        version_ = next_version_();
        note_change_();
    }

    /// Renewed whenever the content may change (production, host writes); kernels use it to
    /// cache device-specific layouts of persistent data. Versions come from one process-wide
    /// counter: two objects never share one, so a kernel that cached one object's version
    /// never mistakes another object (new inputs of the same shape) for it.
    uint64_t version() const { return version_; }

    /// First leading row from which the content may differ from version `since`:
    /// kUnchanged if it is the same, 0 if anything may differ. Rows count along the
    /// dimension the producer and its consumers grow (tokens, pages, blocks); kernels
    /// that cache device layouts re-pack and upload only from there.
    static constexpr size_t kUnchanged = static_cast<size_t>(-1);
    size_t changed_from(uint64_t since) const {
        if (since == version_) return kUnchanged;
        // `since` must be one of this object's recent versions: anything else (another
        // object's version, or one older than the records) may differ everywhere.
        auto it = std::find_if(changes_.begin(), changes_.end(),
                               [since](const std::pair<uint64_t, size_t>& c) { return c.first == since; });
        if (it == changes_.end()) return 0;
        size_t m = kUnchanged;
        for (++it; it != changes_.end(); ++it) m = std::min(m, it->second);
        return m;
    }
    /// The producer of the current version narrows its change record (default: everything).
    void set_changed_from(size_t row) {
        if (!changes_.empty() && changes_.back().first == version_) changes_.back().second = row;
    }

    // ---- raw host interop (Python boundary, tests) -------------------------
    void set_field_from_host(size_t i, const void* src, DType dtype, const std::vector<size_t>& shape,
                             Location dst = Location::HOST) {
        Field& f = fields_.at(i);
        if (dtype != f.dtype)
            throw TypeError(type_name() + "." + f.name + " expects " + dtype_name(f.dtype) + " but got " +
                            dtype_name(dtype));
        if (i == 0 || !resident_on(dst)) bind(dst);
        resize_field_(i, shape);
        write_from_host_(f, dst, src);
        version_ = next_version_();
        note_change_();
    }

    void read_field_to_host(size_t i, void* dst) const {
        const Field& f = fields_.at(i);
        if (!f.bytes()) return;
        if (!residency_) throw LocationError(type_name() + " holds no data");
        Location src = first_resident_();
        f.replicas[static_cast<size_t>(src)]->read_to_host(dst, f.bytes());
    }

protected:
    size_t add_field(const std::string& name, DType dtype) {
        fields_.push_back(Field{name, dtype, {}, {}, {}});
        return fields_.size() - 1;
    }

    /// Resize a field on the current home location (allocates there).
    void resize_field_(size_t i, const std::vector<size_t>& shape) {
        Field& f = fields_.at(i);
        if (!resident_on(home_))
            throw LocationError(type_name() + " must be bound to a location before it is resized");
        f.shape = shape;
        auto& rep = f.replicas[static_cast<size_t>(home_)];
        if (!rep || rep->bytes() != f.bytes()) rep = f.bytes() ? acquire_(f, home_) : nullptr;
    }

    /// A buffer of f.bytes() on l: the location's spare if it has that size, else a new one.
    std::shared_ptr<DeviceBuffer> acquire_(Field& f, Location l) {
        auto& spare = f.spares[static_cast<size_t>(l)];
        if (spare && spare->bytes() == f.bytes()) return std::move(spare);
        spare.reset();
        return UnifiedRuntime::get().handler(l).allocate(f.bytes());
    }

    void* field_ptr_(size_t i, Location l) const {
        if (!resident_on(l))
            throw LocationError(type_name() + " is resident on " + to_string(residency()) + " but accessed on " +
                                to_string(l));
        auto& rep = fields_.at(i).replicas[static_cast<size_t>(l)];
        return rep ? rep->data() : nullptr;
    }

    void check_dtype_(size_t i, DType want) const {
        if (fields_.at(i).dtype != want)
            throw TypeError(type_name() + "." + fields_[i].name + " has element type " + dtype_name(fields_[i].dtype) +
                            ", requested " + dtype_name(want));
    }

    void write_from_host_(Field& f, Location dst, const void* src) {
        if (f.bytes()) f.replicas[static_cast<size_t>(dst)]->write_from_host(src, f.bytes());
    }

private:
    Location first_resident_() const {
        if (resident_on(home_)) return home_;
        for (Location l : kAllLocations)
            if (resident_on(l)) return l;
        throw LocationError(type_name() + " holds no data");
    }

    void transfer_(Location src, Location dst, const std::string& tag, uint64_t fields = ~uint64_t(0)) {
        if (src == dst) throw LocationError("move/copy of " + type_name() + " from " + to_string(src) + " to itself");
        if (!resident_on(src))
            throw LocationError("cannot transfer " + type_name() + " from " + to_string(src) + ": resident on " +
                                to_string(residency()));
        auto& rt = UnifiedRuntime::get();
        for (size_t i = 0; i < fields_.size(); ++i) {
            auto& f = fields_[i];
            auto& d = f.replicas[static_cast<size_t>(dst)];
            if (i < 64 && !((fields >> i) & 1u)) {  // not needed on dst: no (stale) copy there
                if (d && d->bytes() <= kSpareBytes) f.spares[static_cast<size_t>(dst)] = std::move(d);
                d.reset();
                continue;
            }
            if (!f.bytes()) { d.reset(); continue; }
            if (!d || d->bytes() != f.bytes()) d = acquire_(f, dst);
            rt.transfer(*f.replicas[static_cast<size_t>(src)], *d, f.bytes(), tag);
        }
        residency_ |= loc_bit(dst);
    }

    void note_change_() {  // the newest versions' change records, in order
        changes_.emplace_back(version_, 0);
        if (changes_.size() > 16) changes_.erase(changes_.begin());
    }
    static uint64_t next_version_() {
        static std::atomic<uint64_t> counter{0};
        return ++counter;
    }

    std::vector<Field> fields_;
    Location home_ = Location::HOST;
    uint8_t residency_ = loc_bit(Location::HOST);
    uint64_t version_ = next_version_();
    std::vector<std::pair<uint64_t, size_t>> changes_{{version_, 0}};  // (version, first changed row)
};

// ---------------------------------------------------------------------------
// Typed data: primary field "data" of element type T plus optional fields
// ---------------------------------------------------------------------------

template <typename T, DataRole R>
class Data : public DataBase {
public:
    using value_type = T;
    static constexpr DataRole kRole = R;

    Data() { add_field("data", dtype_of<T>()); }
    DataRole role() const override { return R; }

    const std::vector<size_t>& shape() const { return field(0).shape; }
    size_t numel() const { return field(0).numel(); }
    size_t dim(size_t i) const { return i < shape().size() ? shape()[i] : 0; }

    /// Allocate the primary field on the producer's location.
    void resize(const std::vector<size_t>& shape) { resize_field_(0, shape); }
    T* data(Location l) { check_dtype_(0, dtype_of<T>()); return static_cast<T*>(field_ptr_(0, l)); }
    const T* data(Location l) const { check_dtype_(0, dtype_of<T>()); return static_cast<const T*>(field_ptr_(0, l)); }

    template <typename U> void resize_field(size_t i, const std::vector<size_t>& shape) {
        check_dtype_(i, dtype_of<U>());
        resize_field_(i, shape);
    }
    template <typename U> U* field_data(size_t i, Location l) {
        check_dtype_(i, dtype_of<U>());
        return static_cast<U*>(field_ptr_(i, l));
    }
    template <typename U> const U* field_data(size_t i, Location l) const {
        check_dtype_(i, dtype_of<U>());
        return static_cast<const U*>(field_ptr_(i, l));
    }

    /// Host convenience: place `values` on `l` with the given shape.
    void assign(const std::vector<T>& values, const std::vector<size_t>& shape, Location l = Location::HOST) {
        set_field_from_host(0, values.data(), dtype_of<T>(), shape, l);
        if (numel() != values.size()) throw FormatError(type_name() + ": shape does not match value count");
    }
    template <typename U> void assign_field(size_t i, const std::vector<U>& values, const std::vector<size_t>& shape,
                                            Location l = Location::HOST) {
        set_field_from_host(i, values.data(), dtype_of<U>(), shape, l);
    }
    std::vector<T> to_vector() const { return field_to_vector<T>(0); }
    template <typename U> std::vector<U> field_to_vector(size_t i) const {
        check_dtype_(i, dtype_of<U>());
        std::vector<U> out(field(i).numel());
        read_field_to_host(i, out.data());
        return out;
    }

protected:
    template <typename U> size_t add_typed_field(const std::string& name) { return add_field(name, dtype_of<U>()); }
};

// ---------------------------------------------------------------------------
// Table II pipeline data types. Users derive their own semantic types from
// these (e.g. `class FP8Index : public MemoryIndex<uint8_t>`).
// ---------------------------------------------------------------------------

#define HETEROLLM_DATA_TYPE(NAME, ROLE)                                   \
    template <typename T>                                                  \
    class NAME : public Data<T, DataRole::ROLE> {                          \
    public:                                                                \
        std::string type_name() const override { return #NAME; }          \
    };

/// Memory generated by the LLM (e.g. the KV cache).
HETEROLLM_DATA_TYPE(Memory, MEMORY)
/// Search index over memory (e.g. lightweight key indexing vectors).
HETEROLLM_DATA_TYPE(MemoryIndex, MEMORY_INDEX)
/// Input/query used to compute relevancy scores and pipeline outputs.
HETEROLLM_DATA_TYPE(InputQuery, INPUT_QUERY)
/// Relevancy score between the input query and memory entries.
HETEROLLM_DATA_TYPE(Score, SCORE)
/// Selected memory entries (mode=memory).
HETEROLLM_DATA_TYPE(RetMemory, RET_MEMORY)
/// Output produced by the pipeline.
HETEROLLM_DATA_TYPE(Output, OUTPUT)
#undef HETEROLLM_DATA_TYPE

/// Indices of selected memory entries (mode=index).
template <typename I = int32_t>
class RetIndex : public Data<I, DataRole::RET_INDEX> {
public:
    std::string type_name() const override { return "RetIndex"; }
};

/// Placeholder for the unused RetIndex/RetMemory slot of a mode-specialized stage.
class NoData : public DataBase {
public:
    static constexpr DataRole kRole = DataRole::NONE;
    using value_type = void;
    DataRole role() const override { return DataRole::NONE; }
    std::string type_name() const override { return "NoData"; }
};

template <typename D>
constexpr bool is_data_v = std::is_base_of_v<DataBase, D>;

/// Name of the pipeline slot a data object occupies: its role for the
/// standard MPP roles, its type name for custom (user-defined) roles.
inline std::string slot_key(const DataBase& d) {
    return d.role() == DataRole::CUSTOM ? d.type_name() : std::string(role_name(d.role()));
}

}  // namespace heterollm

#endif  // HETEROLLM_DATA_H_
