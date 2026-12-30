/-! Must fail the audit: the theorem looks proved, but its lemma is not. -/

theorem buried (n : Nat) : n + 1 = 1 + n := sorry

theorem looks_proved (n : Nat) : n + 1 = 1 + n := buried n

#print axioms looks_proved
