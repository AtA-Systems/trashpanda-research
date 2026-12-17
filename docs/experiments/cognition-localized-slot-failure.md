# Research backlog · Localized latent-slot failure

**[COG-RQ-017](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Questions) · deferred at MS2 review, 2026-12-17.** This is separate from the engineering investigations. [14G](../../reports/cognition/e14g/) localized functional defects; [14H](../../reports/cognition/e14h/) provides diagnostic evidence of delayed convergence but failed exact replay. Neither establishes the training mechanism. Revisit if bounded training still leaves costly failures or scaling changes their frequency. A hybrid evolutionary search followed by gradient refinement remains a fallback, not an active experiment.

**Question.** What makes particular output slots of independently trained encoders fail while neighboring slots and validity decisions remain accurate? Can failure be predicted before convergence, prevented without partner feedback, or repaired without disrupting other slots?

**Evidence to preserve.** Two Spanish 14D refits under cosine training had causal fact-row-1 payload defects on 14E validation. One English 14F refit under the stable schedule failed certification and integration; query-row-17 error dominated its branching validation MSE. The latter is not yet a causal identification. Both locations have within-bank index 1. Three enriched observations do not estimate prevalence or establish a common cause, language effect, positional bias or schedule difference.

**Discriminating experiments for later:**

- Permute physical query rows, target bank positions and serialized token order independently, with inverse maps at the interface. Does the failure follow the learned vector, physical position, semantic role, or token position?
- Cross initialization and batch order independently on fixed parents. Log when paired-label separation, attention to the relevant spans, and row gradients diverge. Separate poor routing from missing information in shared token states using frozen-state readout tests and controlled interventions.
- Compare query reset, continued optimization, shared-feature changes and prevention on a prospectively drawn cohort. Match exposure and report compute, screening false accepts/rejects, first-attempt yield and post-repair yield separately. Do not combine challenge and representative denominators.

**Interpretive limit.** An output transplant localizes downstream dependence. A successful query-only repair shows that the frozen representation sufficed in those cases. Neither establishes how training produced the defect. Retain unsuccessful counterexamples and record future predictions before testing them.