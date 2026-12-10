/**
 * @file fused.h
 * @brief Fusion of two adjacent stages into a single stage (Section IV-B / V-C).
 *
 * Fused<S1, S2> consumes S1's inputs plus S2's inputs not produced by S1 and
 * produces S2's outputs; S1's outputs consumed by S2 become on-chip
 * intermediates and disappear from the pipeline (and from its communication).
 * The default kernels execute the two sub-stages back-to-back on the fused
 * stage's location, so a fused pipeline is functional before a developer
 * writes the truly fused kernel: derive from Fused, override run_df_kernel
 * (or run_dense_kernel) and call declare_native({Location::DF}).
 */
#ifndef HETEROLLM_FUSED_H_
#define HETEROLLM_FUSED_H_

#include <memory>
#include <tuple>
#include <type_traits>

#include "stage.h"

namespace heterollm {
namespace detail {

template <typename... Ts> struct tlist {};

template <typename T, typename L> struct tl_contains;
template <typename T, typename... Ts>
struct tl_contains<T, tlist<Ts...>> : std::bool_constant<(std::is_same_v<T, Ts> || ...)> {};
template <typename T, typename... Ts>
struct tl_contains<T, std::tuple<Ts...>> : std::bool_constant<(std::is_same_v<T, Ts> || ...)> {};

template <typename L, typename T> struct tl_append_unique;
template <typename... Ts, typename T> struct tl_append_unique<tlist<Ts...>, T> {
    using type = std::conditional_t<tl_contains<T, tlist<Ts...>>::value, tlist<Ts...>, tlist<Ts..., T>>;
};

/// Append each of Cands... to L unless it is in Excl or already present.
template <typename L, typename Excl, typename... Cands> struct tl_add;
template <typename L, typename Excl> struct tl_add<L, Excl> { using type = L; };
template <typename L, typename Excl, typename C, typename... Rest> struct tl_add<L, Excl, C, Rest...> {
    using next = std::conditional_t<tl_contains<C, Excl>::value, L, typename tl_append_unique<L, C>::type>;
    using type = typename tl_add<next, Excl, Rest...>::type;
};

template <typename L> struct to_in;
template <typename... Ts> struct to_in<tlist<Ts...>> { using type = In<Ts...>; };
template <typename Tuple> struct tuple_to_out;
template <typename... Ts> struct tuple_to_out<std::tuple<Ts...>> { using type = Out<Ts...>; };
template <typename Tuple> struct tuple_to_tlist;
template <typename... Ts> struct tuple_to_tlist<std::tuple<Ts...>> { using type = tlist<Ts...>; };

template <typename S1, typename S2, typename S2In = typename S2::inputs> struct fused_in;
template <typename S1, typename S2, typename... S2Ins> struct fused_in<S1, S2, std::tuple<S2Ins...>> {
    using type = typename to_in<
        typename tl_add<typename tuple_to_tlist<typename S1::inputs>::type, typename S1::outputs, S2Ins...>::type>::type;
};

}  // namespace detail

template <typename S1, typename S2>
using fused_in_t = typename detail::fused_in<S1, S2>::type;
template <typename S2>
using fused_out_t = typename detail::tuple_to_out<typename S2::outputs>::type;

template <typename S1, typename S2, typename InL = fused_in_t<S1, S2>, typename OutL = fused_out_t<S2>>
class Fused;

template <typename S1, typename S2, typename... Ins, typename... Outs>
class Fused<S1, S2, In<Ins...>, Out<Outs...>> : public TypedStage<In<Ins...>, Out<Outs...>> {
    using Base = TypedStage<In<Ins...>, Out<Outs...>>;

public:
    Fused(std::shared_ptr<S1> first, std::shared_ptr<S2> second, std::string name = "")
        : Base(name.empty() ? first->name() + "+" + second->name() : name),
          first_(std::move(first)), second_(std::move(second)) {
        for (Location l : kAccelerators)
            if (first_->has_native(l) && second_->has_native(l)) this->declare_native({l});
    }
    StageKind kind() const override { return StageKind::FUSED; }
    std::vector<StageKind> covers() const override {
        auto c = first_->covers();
        for (auto k : second_->covers()) c.push_back(k);
        return c;
    }
    S1& first() { return *first_; }
    S2& second() { return *second_; }

    uint64_t input_fields(const std::type_index& t) const override {
        uint64_t m = 0;
        for (const BaseStage* st : {static_cast<const BaseStage*>(first_.get()), static_cast<const BaseStage*>(second_.get())})
            for (auto& sp : st->input_specs())
                if (sp.type == t) m |= st->input_fields(t);
        return m ? m : ~uint64_t(0);
    }

protected:
    void run_ref_kernel(const Ins&... ins, Outs&... outs) override { sequential_(ins..., outs...); }
    void run_dense_kernel(const Ins&... ins, Outs&... outs) override { sequential_(ins..., outs...); }
    void run_df_kernel(const Ins&... ins, Outs&... outs) override { sequential_(ins..., outs...); }

    /// Unfused fallback: run both sub-stages on this stage's location.
    void sequential_(const Ins&... ins, Outs&... outs) {
        auto avail = std::tuple<const Ins*..., Outs*...>(&ins..., &outs...);
        typename S1::outputs inter;  // intermediates (stay on this device)
        first_->set_device(this->here());
        second_->set_device(this->here());
        invoke_(*first_, static_cast<typename S1::inputs*>(nullptr), static_cast<typename S1::outputs*>(nullptr), avail,
                inter);
        invoke_(*second_, static_cast<typename S2::inputs*>(nullptr), static_cast<typename S2::outputs*>(nullptr),
                avail, inter);
    }

private:
    template <typename T, typename Avail, typename Inter> static const T& in_(Avail& avail, Inter& inter) {
        if constexpr (detail::tl_contains<T, std::tuple<Ins...>>::value) return *std::get<const T*>(avail);
        else return std::get<T>(inter);
    }
    template <typename T, typename Avail, typename Inter> static T& out_(Avail& avail, Inter& inter) {
        if constexpr (detail::tl_contains<T, std::tuple<Outs...>>::value) return *std::get<T*>(avail);
        else return std::get<T>(inter);
    }
    template <typename Stage, typename... SI, typename... SO, typename Avail, typename Inter>
    static void invoke_(Stage& s, std::tuple<SI...>*, std::tuple<SO...>*, Avail& avail, Inter& inter) {
        s.execute(in_<SI>(avail, inter)..., out_<SO>(avail, inter)...);
    }

    std::shared_ptr<S1> first_;
    std::shared_ptr<S2> second_;
};

/// Deduction helper: fuse(rel, ret) -> shared_ptr<Fused<Rel, Ret>>.
template <typename S1, typename S2>
std::shared_ptr<Fused<S1, S2>> fuse(std::shared_ptr<S1> a, std::shared_ptr<S2> b, std::string name = "") {
    return std::make_shared<Fused<S1, S2>>(std::move(a), std::move(b), std::move(name));
}

}  // namespace heterollm

#endif  // HETEROLLM_FUSED_H_
