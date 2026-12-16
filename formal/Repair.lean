/-
  Counting bounds and finite checks for linear codes.
  Core Lean 4 only (no Mathlib).  Arithmetic lemmas are proved in general.
  Finite instances over GF(2) are decided by evaluation (`native_decide`).
-/

/-! ## Arithmetic lemmas -/

/-- Counting step in the remark after Theorem 1 (full row spaces, `M ≤ q^(a+1)`), with `A = q^(a+1)` and `B = q^(k-a-1)`:
    `M ≤ A` active subspaces of `B` vectors each do not fill a space of `A*B` vectors. -/
theorem count_core (M A B : Nat) (hM : M ≤ A) (hA : 2 ≤ A) (hB : 1 ≤ B) :
    M * (B - 1) + 1 < A * B := by
  have h1 : M * (B - 1) ≤ A * (B - 1) := Nat.mul_le_mul_right _ hM
  have h2 : A * (B - 1) + A = A * B := by
    have : A * (B - 1) + A = A * (B - 1 + 1) := by rw [Nat.mul_add, Nat.mul_one]
    rw [this, Nat.sub_add_cancel hB]
  omega

theorem two_le_pow_succ (q a : Nat) (hq : 2 ≤ q) : 2 ≤ q ^ (a + 1) := by
  have h : q ^ 1 ≤ q ^ (a + 1) := Nat.pow_le_pow_right (by omega) (by omega)
  rw [Nat.pow_one] at h
  omega

theorem one_le_pow (q n : Nat) (hq : 2 ≤ q) : 1 ≤ q ^ n :=
  Nat.pow_pos (by omega)

/-- Remark after Theorem 1: with at most `q^(a+1)` active receivers, whose subspaces have at most
    `q^(k-a-1)` vectors each, some vector of `F_q^k` lies outside all of them. -/
theorem count_step (q k a M : Nat) (hq : 2 ≤ q) (hk : a + 1 ≤ k) (hM : M ≤ q ^ (a + 1)) :
    M * (q ^ (k - a - 1) - 1) + 1 < q ^ k := by
  have h := count_core M (q ^ (a + 1)) (q ^ (k - a - 1)) hM (two_le_pow_succ q a hq)
    (one_le_pow q _ hq)
  have e : q ^ (a + 1) * q ^ (k - a - 1) = q ^ k := by
    rw [← Nat.pow_add]; congr 1; omega
  rw [e] at h
  exact h

/-- Special value of the covering number: for `2 ≤ Y ≤ X` (read `X = q^ρ`, `Y = q^(a+1)`,
    `ρ ≥ a+1`) the quotient `(X*Y - 1)/(X - 1)` lies strictly between `Y` and `Y + 1`
    or equals `Y + 1`, so its ceiling is `Y + 1 = q^(a+1) + 1`. -/
theorem theta_core (X Y : Nat) (hY : 2 ≤ Y) (hXY : Y ≤ X) :
    Y * (X - 1) < X * Y - 1 ∧ X * Y - 1 ≤ (Y + 1) * (X - 1) := by
  have hX : 1 ≤ X := by omega
  have e1 : Y * (X - 1) + Y = X * Y := by
    have : Y * (X - 1) + Y = Y * (X - 1 + 1) := by rw [Nat.mul_add, Nat.mul_one]
    rw [this, Nat.sub_add_cancel hX, Nat.mul_comm]
  have e2 : (Y + 1) * (X - 1) = Y * (X - 1) + (X - 1) := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- The same statement with powers: `ρ ≥ c ≥ 1` gives `Θ_q(ρ, c-1) = q^c + 1`. -/
theorem theta_spread (q rho c : Nat) (hq : 2 ≤ q) (hc : 1 ≤ c) (h : c ≤ rho) :
    q ^ c * (q ^ rho - 1) < q ^ (rho + c) - 1 ∧
    q ^ (rho + c) - 1 ≤ (q ^ c + 1) * (q ^ rho - 1) := by
  have hY : 2 ≤ q ^ c := by
    have := two_le_pow_succ q (c - 1) hq
    rwa [Nat.sub_add_cancel hc] at this
  have hXY : q ^ c ≤ q ^ rho := Nat.pow_le_pow_right (by omega) h
  have := theta_core (q ^ rho) (q ^ c) hY hXY
  rwa [← Nat.pow_add] at this

/-- Theorem 1, part 1 (exact threshold): `X = q^ρ`, `C = q^(ρ+a+1)/X`-free form.  If
    `M (X-1) + 2 ≤ X*C` (that is `M < Θ`) and the quotient still has `X*Y ≥ X*C` vectors,
    the forbidden union `1 + M (X-1)` (in units of `q^j`) does not fill it. -/
theorem threshold_step (M X C Y : Nat) (h : M * (X - 1) + 2 ≤ X * C) (hC : C ≤ Y) :
    M * (X - 1) + 1 < X * Y := by
  have h1 : X * C ≤ X * Y := Nat.mul_le_mul_left _ hC
  omega

/-- Proposition 4 (field penalty): if any `t` columns are independent, a loss set of size
    `j ≤ r + b` leaves at most `b + r - t` dimensions. -/
theorem penalty (j rk b r t : Nat) (hj : j ≤ r + b) (hrk : min j t ≤ rk) (ht : t ≤ r) :
    j - rk ≤ b + r - t := by
  omega


/-! ## Finite instances over GF(2); vectors are bit masks -/

def choose {α : Type} : List α → Nat → List (List α)
  | _, 0 => [[]]
  | [], _ + 1 => []
  | x :: xs, n + 1 => (choose xs n).map (x :: ·) ++ choose xs (n + 1)

/-- All two-dimensional subspaces of `F_2^k`, each as a basis pair `(u, v)` with `u < v`.
    A subspace appears three times, which is harmless for universal statements. -/
def planes (k : Nat) : List (Nat × Nat) :=
  (List.range (2 ^ k)).flatMap fun u =>
    (List.range (2 ^ k)).filterMap fun v => if 0 < u ∧ u < v then some (u, v) else none

/-- The plane spanned by `p` contains a nonzero vector of `R` (given by its nonzero vectors). -/
def meets (R : List Nat) (p : Nat × Nat) : Bool :=
  R.contains p.1 || R.contains p.2 || R.contains (p.1 ^^^ p.2)

/-- Every plane of `F_2^k` meets some member of the family. -/
def blocks (k : Nat) (F : List (List Nat)) : Bool :=
  (planes k).all fun p => F.any fun R => meets R p

/-- Theorem 1 at `q = 2, k = 4, D = 3, a = 1` (`ρ = 1`, threshold `Θ = 7`):
    the seven points of a three-dimensional subspace block every plane ... -/
theorem short_file_blocked :
    blocks 4 ((List.range 8).drop 1 |>.map fun x => [x]) = true := by native_decide

/-- ... and no six points of `F_2^4` do. -/
theorem short_file_free :
    ((choose ((List.range 16).drop 1) 6).all fun S => !(blocks 4 (S.map fun x => [x]))) = true := by
  native_decide

/-- Multiplication in GF(4) = {0, 1, ω, ω+1} on two-bit masks. -/
def mul4 (x y : Nat) : Nat :=
  if x = 0 ∨ y = 0 then 0 else
  if x = 1 then y else if y = 1 then x else
  if x = 2 ∧ y = 2 then 3 else if x = 3 ∧ y = 3 then 2 else 1

/-- The five lines of GF(4)^2, as two-dimensional subspaces of `F_2^4` (vector `x + 4y`). -/
def spread : List (List Nat) :=
  [[4, 8, 12]] ++ (List.range 4).map fun b => [1, 2, 3].map fun x => x + 4 * mul4 b x

/-- Theorem 1 at `q = 2, k = 5, D = 3, a = 1` (`ρ = 2`, threshold `Θ = 5`):
    the five spread members block every plane of `F_2^5` ... -/
theorem spread_blocked : blocks 5 spread = true := by native_decide

/-- ... and any four of these five spread members leave a plane free (subfamilies of this one spread only). -/
theorem spread_free :
    ((choose spread 4).all fun F => !(blocks 5 F)) = true := by native_decide

/-! ## Outer code with two redundant packets (Proposition 5), binary field; total failing pattern counts only -/

def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

def popcount (n m : Nat) : Nat := ((List.range n).filter fun i => m.testBit i).length

/-- Rank of the parity-check columns indexed by mask `m`; a column is a direction in {1,2,3}. -/
def rankOf (cols : List Nat) (m : Nat) : Nat :=
  let E := (List.range cols.length).filter fun i => m.testBit i
  match E.map fun i => cols.getD i 0 with
  | [] => 0
  | c :: cs => if cs.all (· == c) then 1 else 2

def assignments : Nat → List (List Nat)
  | 0 => [[]]
  | n + 1 => (assignments n).flatMap fun l => [1, 2, 3].map (· :: l)

def classCount (cols : List Nat) (c : Nat) : Nat := (cols.filter (· == c)).length

/-- For every assignment of `n` columns to the three directions and budget `a`:
    no loss pattern of at most `a+1` packets leaves more than `a` dimensions,
    every pattern of at least `a+3` packets does, and the number of failing patterns of
    exactly `a+2` packets is the sum of `binom g_j (a+2)` over the directions. -/
def twoEndings (n a : Nat) : Bool :=
  (assignments n).all fun cols =>
    let masks := List.range (2 ^ n)
    let fails := fun m => decide (popcount n m - rankOf cols m > a)
    (masks.all fun m => popcount n m ≤ a + 1 → !(fails m)) &&
    (masks.all fun m => popcount n m ≥ a + 3 → fails m) &&
    ((masks.filter fun m => popcount n m = a + 2 ∧ fails m).length ==
      binom (classCount cols 1) (a + 2) + binom (classCount cols 2) (a + 2) +
      binom (classCount cols 3) (a + 2))

theorem two_endings_n6_a0 : twoEndings 6 0 = true := by native_decide
theorem two_endings_n6_a1 : twoEndings 6 1 = true := by native_decide
theorem two_endings_n7_a2 : twoEndings 7 2 = true := by native_decide

/-- Exchange step in the proof of Proposition 5: moving a column from a direction with
    `g ≥ a+3` columns to one with `g0 ≤ a+1` columns lowers the count. -/
theorem exchange_small :
    ((List.range 8).all fun a => (List.range (a + 2)).all fun g0 =>
      (List.range 12).all fun g => g < a + 3 || decide (binom g0 (a + 1) < binom (g - 1) (a + 1))) = true := by
  native_decide

#print axioms threshold_step
#print axioms penalty
#print axioms count_step
#print axioms theta_spread
#print axioms spread_blocked
