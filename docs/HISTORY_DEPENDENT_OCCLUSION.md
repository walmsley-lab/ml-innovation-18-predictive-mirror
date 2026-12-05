# Identifiable history: same final observation, different future

Pairs share the exact last observed RGB frame (fully occluded) but
show **opposite incoming trajectories** earlier in the context.
Their held-out future images differ by direction and object-return
position. No predictor operating only on the final frame can
disambiguate this pair.

```bash
# Frozen last-frame persistence, analyst readout and oracle controls:
python -m experiments.paired_occlusion_histories --seeds 11 23 41
# An independently trained RGB-only checkpoint:
python -m experiments.paired_occlusion_histories \
  --checkpoint runs/rgb-world-ladder-training/cnn-seed11-mixed-best.npz --model cnn
python -m unittest tests.test_paired_occlusion_histories -v
```

The runner compares intact, reset (repeat final frame), and
shuffled (reverse earlier frames, preserve final) inputs. It scores
**every** future frame via the guarantee-reappearance evaluator,
including the object-return side, location, timing, and color mass.
The global pair contrast reports whether two different histories
produce different forecasts. Oracle-truth output is explicitly
a scorer sanity check, not a learned-model win.

The non-neural **observed-history motion fit** detects the benchmark's
known colored disc and fixed occluder from RGB. It uses no future
truth or simulator positions, but is intentionally a strong
environment-specific prior.

The repeated-frame reset destroys velocity while preserving final RGB;
shuffling tests sensitivity to ordering but may create unnatural
sequences. These are diagnostics, not guaranteed causal proof that
one specific memory pathway drives the forecast.

## Does the recurrent state retain the return side when the RGB forecast misses?

Run the paired-choice assay with a frozen predictive RGB NCA. This example
trains one small checkpoint and evaluates its matching random initialization.

```bash
python -m experiments.object_permanence_campaign --models nca --seeds 11 \
  --steps 25 --train-pairs 12 --val-pairs 4 --test-pairs 6
python -m experiments.paired_choice_occlusion --initialization-seed 11 \
  --checkpoint runs/object-permanence-campaign/nca-seed11-best.npz
```

Each test seed supplies opposite trajectories with an identical last hidden
frame. During the final two observed frames, the intervention zeros messages
from neighboring hidden cells. It preserves a cell's own state, observed RGB
and prediction-error inputs. The original weights resume before the first
open-loop step. The visible control draws the same disc in front of the
barrier and applies the same intervention at the same times.

A linear probe measures the difference in average hidden activity between the
two halves of the image after that first open-loop step. Its direction and
midpoint come from intact, occluded training examples. The abstention cutoff
is the 25th percentile of absolute margins on intact occluded validation
clips. Both are frozen across the four test conditions. Each clip supplies
one signed margin for both decisions. The forced choice uses its sign (ties
go left), and the optional choice abstains at or below the cutoff. The JSON
preserves trial order, margins, choices and RGB misses on the true return
frame, as determined by the existing color-mass evaluator.

This measures direction accessible to an external decoder and the sensitivity
of its margin to the intervention. The abstention rule is imposed by the
experimenter. A trace of the last visible position suffices to infer the side
in this world. Held-out seeds can repeat the same speed and vertical offset,
so the number of clips overstates the diversity of trajectories.
