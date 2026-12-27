# Theory

## Setting
A batch of N units with features is fixed. A reference model r and candidates
c_1,...,c_K (cascades) are fitted and locked before any batch label is read.
For a candidate c let d_i = 1[c_i != y_i] - 1[r_i != y_i] in {-1,0,1}, and
Delta = (1/N) sum d_i. The contract is Delta < eps. The labels y_i are fixed
unknown numbers; all randomness comes from the labelling order, a uniformly
random permutation sigma drawn at lock time. No i.i.d. assumption is used.

## Proposition 1 (disagreement support; known)
Let A = {i : c_i != r_i}. Then d_i = 0 outside A, so N Delta = sum_{i in A} d_i.
A is computable without labels. If |A| < eps N then Delta < eps with certainty.
*Proof.* Equal outputs give equal loss for any y; |d_i| <= 1. ∎
This identity underlies earlier audit work (RELATED_WORK.md) and is not claimed as new.

## Theorem 1 (exact fixed-sample test, binary labels)
Let K = |A| and H = #{i in A : d_i = +1}. Then d_i = -1 on the rest of A, so
N Delta = 2H - K, and Delta >= eps iff H >= H0 := ceil((K + eps N)/2).
Draw n units of A uniformly without replacement and observe h harmful ones.
p = P[Hypergeom(K, H0, n) <= h] is a valid p-value for Delta >= eps (p := 0 if H0 > K).
*Proof.* For true count H >= H0 the observed count is Hypergeom(K,H,n), which is
stochastically increasing in H; so P_H(p <= a) <= P_{H0}(p <= a) <= a. ∎

## Theorem 2 (anytime-valid test)
Draw A in the order induced by sigma, giving D_1, D_2, ... . Let T = eps N,
S_t = D_1 + ... + D_t and m_t = (T - S_{t-1})/(K - t + 1). For a fixed f in [0,1)
define W_t = W_{t-1} [1 + f (m_t - D_t)/(1 - m_t)] when -1 < m_t < 1, else W_t = W_{t-1}.
If sum_{A} d_i >= T, then W is a nonnegative supermartingale with W_0 = 1.
*Proof.* E[D_t | past] = (sum_A d - S_{t-1})/(K-t+1) >= m_t. Since D_t <= 1 the
factor is at least 1 - f > 0, and its conditional mean is at most 1. ∎
A fixed average over several f is again a supermartingale. By Ville's inequality,
p_t = 1/max_{s<=t} W_s is valid at every stopping time. If S_t + (K - t) < T the
null is arithmetically false and p_t := 0. (Betting construction: Waudby-Smith &
Ramdas 2023.)

## Theorem 3 (one label stream certifies a whole ladder)
Let c_1, ..., c_K be ordered before labelling, and test them in that order, each at
full level alpha on its own disagreement set A_k in sigma's order, stopping at the
first that is not certified. Then P[some certified c_k has Delta_k >= eps] <= alpha,
although labels are reused across rungs.
*Proof.* sigma restricted to any fixed set A_k is a uniform ordering of A_k, so
the draws used for rung k are a valid without-replacement sample whatever other
labels were bought. Let k* be the first rung with Delta >= eps; it is a fixed
(non-random) index. Any false certification requires rung k* to be certified,
because no later rung is reached otherwise. That event has probability <= alpha. ∎
With strata known before labelling, a rung passes only if every stratum passes;
if one stratum is null the same bound applies (intersection-union).

## Corollary (cascades)
For a cascade that defers to r when the cheap model's confidence is below tau,
A_tau is contained in the non-deferred set and shrinks as tau increases. The
disagreement rate, not the error rate, governs how many labels are needed.

## Theorem 4 (class-conditional certificate)
Goal: (1/N_c) sum_{y_i = c} d_i < eps, where the class size N_c is unknown.
(i) Label the first m units of sigma; if k are of class c, let
N_low = N - U, with U the exact one-sided (1 - a0) upper bound on the number of
non-c units given m - k of them in the sample. Then P[N_low > N_c] <= a0.
(ii) On A, with values d_i 1[y_i = c], run Theorem 2 with T_low = eps N_low and
level alpha - a0. Certification of a violating candidate has probability <= alpha.
*Proof.* Suppose sum_A d_i 1[y_i=c] >= T_c := eps N_c. On {N_low <= N_c} we have
T_low <= T_c. **Lemma:** pathwise under this null, the running maximum of wealth
computed with threshold T_low never exceeds that computed with T_c. Indeed
(m - d)/(1 - m) is nondecreasing in m for d <= 1. If the T_c process has m_t >= 1,
the null forces all remaining values to be 1, so the T_low factor is <= 1. Once the
T_low process has m_t <= -1 it stays there and its wealth is frozen. Arithmetic
rejection at T_low implies it at T_c. Hence rejection with T_low implies rejection
with the fixed threshold T_c, which has probability <= alpha - a0. Add a0 for the
event N_low > N_c. ∎
The dependence between N_low and the audit draws is harmless because the argument
never conditions on N_low. A rung is certified only if the overall test and every
class test pass.

## What none of this says
Nothing about units outside the locked batch. Nothing about subgroups not declared
as strata or classes. Validation data choose the ladder but carry no guarantee.
Labels are assumed correct. A lock protects against accidents, not against someone
who redraws the seed until the audit passes.

## On-demand reference acquisition

For a threshold, freeze the set K of records on which the cheap prediction is
kept, using the cheap confidence alone. The paired difference is zero outside K
because the reference is used there. Theorem 2 applies on K with total threshold
epsilon*N. Reveal a reference prediction only when a sampled unit requires it,
and request a label only if cheap and reference predictions differ. A chunk of
references may be prefetched without selecting later draws; the whole chunk is
counted as acquired. Each rung and each fixed group uses the locked permutation
restricted to its own fixed pool. The first true null argument from Theorem 3
still applies. In the final cascade, acquire all deferred reference predictions
that are not yet cached. Report the union of audit and deferral acquisitions.
If reference predictions are stochastic, freeze the reference implementation
and randomness before auditing. Correctness assumes each callback returns that
same fixed prediction for a unit.
