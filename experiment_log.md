# Experiment log

## 2026-12-09 — 200-step smoke run
- Config: train.py defaults (d_model 512, 4 layers, 16 heads, d_ff 1344, batch 32, context 256, max_lr 3e-4, warmup 20)
- Change / why: first end-to-end test of the training script
- Final val loss: 3.56 (perplexity ≈ 35)
- Samples (prompt "Once upon a time", temp 0.8, top-p 0.9):
```text
Once upon a time, there was a little boy named Spot. She wanted to play with her toys, and Sue!
```

```text
Once upon a time, there was a little girl named Tim. Tim loved to play with him with the fountain. He thought for a tree and had a big red car.
```

```text
Once upon a time, there was a little girl named Tim. She loved to play with her new, a little girl named Lily. Tim had a deep tree.
They played together in the family. She had a big tree with her friends. She said, "I am a small and take toys. You are okay to play with a friend, there. He was a big, big sun. Tom had a little girl named Lily.
After a small sky, "Yes, we want to play too!" The boy said, "Why are you, and you can you more for us. I found a new friend, but you can share the big one. The bird said, "I can give you are you. Do you are that?"
```
- Learned: local patterns come first. The TinyStories opening, punctuation and dialogue format are already right after 200 steps, but grammar breaks within sentences, and names and pronouns don't stay consistent across a story. Expect consistency over longer spans to improve as loss drops.

## 2026-12-10 - 500-step overfitting test on one batch
- Config: (defaults + overfit, 500 steps)
- Change / why: first test of model functionality correctness
- Final val loss: 8.27
- Final train loss: 4e-4
- Printed losses: train loss 9.26 -> 4e-4 on one fixed batch, validation 9.27 -> 5.03 (step 50) -> 8.27
- Result: passed; the pipeline can fit the data, so model, loss, backward and optimizer are wired correctly
- Learned: validation improved for ~50 steps (common words carry over), then rose as the model memorised the batch: overfitting in action

## 2026-12-10 - 5000-step run
- Config: (defaults + 5,000 steps, warmup 100 (2% of steps, per the 1-10% rule of thumb))
- Change / why: test model on a much longer run
- Final val loss: 1.907
- Final train loss: 1.86
- Result: Great final loss. Run took 25 minutes (~27k tokens/s on laptop 4090 gpu)
- Samples (temp 0.8, top-p 0.9):

Prompt: "Once upon a time"

```text
Once upon a time, there was a little girl named Lucy. She loved to explore her garden. One day, she found a tiny, broken piece of paper and started to put the paper in her garden.
As she was mixing, she saw a tiny flower on the ground. She thought, "I can make it stronger!" So, she picked it up and put it in her basket. The flower was so beautiful! Lucy was so happy to see the flower grow.
Lucy was very careful with the flower. She kept it safe and soon, the flower was gone. The flower was happy and thanked Lucy for her help. Lucy learned that it is important to always help others and be kind.
```

```text
Once upon a time, there was a little girl named Mia. She had a small pet dog named Max. Mia and Max liked to play together. They would run and jump all day long.
One day, Mia and Max were playing near a big tree. Mia and Max were very happy. They liked to play together in the park. But then, they saw a big box. The box was full of colors and sizes. Mia and Max wanted to see what was inside the box.
Mia and Max tried to open the box. But when they opened it, they saw a small, shiny shiny thing. It was a big, shiny thing. Mia and Max were very surprised. They played with the shiny thing and became best friends. From that day on, Mia and Max always played together in their park.
```

```text
Once upon a time, there was a little boy named Tim. Tim liked to play outside with his friends. One day, he saw a big tree with lots of branches. Tim wanted to climb the tree. He put on his shoes and went to the top of the tree.
Tim climbed the tree. He was very happy. He wanted to climb the tree. But, there was a big dog named Max. Max was not there. Max wanted to play too. He was scared. He thought, "Maybe I can help you."
Max took a step and pushed the tree. The tree began to shake. The tree fell down, but Max was safe. Max felt better. He and Max became good friends. They played together every day.
```

Prompt: "The quest for good explanations"

```text
The quest for good explanations. He saw a big tree and thought it would be a good place to sit. So, he closed his eyes and closed his eyes.
The j slithered away. He was happy to find a new friend. When he woke up, he saw the big tree with a big smile on his face. He thought, "I will be there to hide!" He crawled under the tree and sat down.
But then, the big tree started to shake. A big bird saw the funny bird and wanted to play too. The bird said, "Stop! That hurt!" The big bird was sad, but he didn't listen. The big bird flew away, and the big bird went away. The big bird and the big bird were very happy.
```

- Learned: More training steps leads to higher quality output; pronouns, grammar, story arc, whose-who, etc. are all better. On the off topic prompt, the overfit model fell into a word salad. The 5000 step model steered into a grammatical story because it learned general patterns in stead of memorizing. Logic across sentences is still weak. 

## 2026-12-10 - TF32 and TF32 + compile on 1000 steps
- Config: 2 runs (defaults, TF32, compile (second run), 1000 steps)
- Change / why: testing if TF32 and TF32+compile increase baseline tokens/s (32,807 @ 200 steps)
- Final val loss: TF32 2.54, TF32+compile 2.61 (diff is noise)
- Final train loss: TF32 2.58, TF32+compile 2.52 (diff is noise)
- Result: both TF32 and TF32+compile increase throughput. baseline 32,800 -> 40,722, 64,589 respectively. TF32+compile is approx. 60% faster than TF32 alone and 2x faster than baseline. 
- Learned: TF32 and compile both speedup training. compile pauses become trivial the more steps we add since the pauses stall for a fixed duration. 

## 2026-12-11 - Full TinyStories run
- Config: (defaults, 40k steps, warmup 2k steps, TF32+compile, temp 0.3 on generate call)
- Change/why: Testing model outputs given more tokens processed (327,680,000) and higher throughput with TF32+compile
- Final val loss: 1.4636
- Result: Trained in 1.41 hours @ 64,600 tok/s with no overfitting (train and val loss match). Grammatical throughout, consistent characters, a clear story arc with a moral. Weak spots include repetition ("the wise owl" three times) and logic slip ("Tom was strong and could open the box. They both tried and tried, but the box did not open")
- Sample (temp 0.3, top-p: 0.9):

Prompt: "Once upon a time"

```text
Once upon a time, there was a little girl named Lucy. She loved to play with her toys and have fun with her friends. One day, Lucy found a big box in her room. She was very excited and wanted to see what was inside.
Lucy tried to open the box, but it was too hard. She asked her big brother, Tom, to help her. Tom was strong and could open the box. They both tried and tried, but the box did not open. They were sad because they could not open it.
Then, Lucy had an idea. She said, "Let's ask our friend, the wise owl, for help." The wise owl agreed, and they went to the wise owl. The owl told them, "I can help you open the box." Lucy and Tom were happy. They opened the box and found a big, shiny key. They learned thatwhen you help others, you can make them happy too.
```

- Learned: Many factors affect the quality of the model output: Training steps, prompt choice, and temperature all can increase the quality of the output (for example, see settings used for this sample)

## 2026-12-12 - Learning-rate sweep
- Config: 5,000 steps, warmup 100, TF32+compile, defaults; 9 lr's from 1e-4 to 1e-1
- Change / why: Finding the best max_lr, since 3e-4 was never tuned.
- Results: 

| LR | Final val loss (5k steps) |
|---|---|
| 1e-4 | 2.260 |
| 3e-4 | 1.887 |
| 6e-4 | 1.727 |
| 1e-3 | 1.662 |
| 1.7e-3 | 1.672 |
| 3e-3 | 1.997 |
| 1e-2 | 2.579 |
| 3e-2 | 3.330 |
| 1e-1 | 3.826 |

1e-1 diverges from step ~500 for ~1000 steps before recovering 
![LR sweep](assets/valid_loss_curve_lr_full.png)
- Learned: 3e-4 was too cautious. The best learning rate sits approx. 2-3x below where instability starts. Higher learning rates win early and lose late. AdamW and clipping make high learning rates surprisingly hard to break.

## 2026-12-13 - 40K run at 1e-3
- Config: 40k steps, warmup 2000, max_lr 1e-3, TF32+compile
- Change / why: Applying what we learned from the 5k step learning rate sweep: 1e-3 had the lowest loss
- Results: val loss 1.412. An improvement compared to the original 40k run at 3e-4 with a val loss of 1.464.
- Sample (0.3 temp, 0.9 top-p):

Prompt: "Once upon a time"

```text
Once upon a time, there was a little boy named Tim. Tim was a very obedient boy. He always did what his mom and dad told him to do. One day, Tim's mom asked him to help her with the laundry. Tim was excited to help.
Tim's mom said, "Tim, please help me with the laundry." Tim was happy to help. He picked up the clothes and put them in the big basket. He was very careful not to drop them.
When they finished the laundry, Tim's mom said, "Good job, Tim! Now we can go to the park." Tim and his mom went to the park. Tim played with his friends and had a lot of fun. When it was time to go home, Tim's mom said, "Thank you for helping me, Tim. You are a very obedient boy." Tim smiled and said, "You're welcome, Mom. I'm happy I could help."
```

- Learned: learning rate sweeps on shorter runs to identify the ideal learning rate can be applied to longer runs. the 5k sweep gave us two similar learning rates to choose from (both sitting just below the rate where instability starts to show): 1.7e-3 and 1e-3. Since the run was longer the choice was to use 1e-3 because longer runs tend to favor lower learning rates. 

## 2026-12-13 - Batch size sweep
- Config: TF32+compile, lr 1e-3, defaults, and separate step sizes, warmups, eval interval, and batch sizes see below:

| Warmup | Batch Size | Steps | Eval Interval
|---|---|---|---|
| 3200 | 1 | 160000 | 1600 |
| 400 | 8 | 20000 | 200 |
| 100 | 32 | 5000 | 50 |
| 50 | 64 | 2500 | 25 |
| 25 | 128 | 1250 | 12 |

- Change / why: Finding the best batch size, since batch size was never tuned
- Results/Learned: ![BS sweep](assets/batchsize_comparison.png)
Batch sweep included batches of size 1, 8, 32, 64, and 128 with a learning rate of 1e-3 (originally tuned for batch 32). With a 41M-token budget for all, batch 32 had the best loss. Batches 8, 64, 128 all finished with a loss around 1.78-1.8. Batch 1 was the outlier finishing with a loss of 2.39 -- with the one caveat being that the learning rate likely held this run back. A slower learning rate would have helped because the gradients are too noisey for this batch size (1e-3 was tuned for batch 32). Smaller batches learn fast early because the weights get updated more often, but they are too noisey to settle into an a low loss. Bigger batches learn slower and don't have enough updates to really lower the loss. A faster learning rate would help with bigger batch sizes. Speed rises with batch size: there was a clear pattern in tok/s from 1 -> 8 -> 32 - 64, and 128 likely would have been fastest if the memory didn't overflow.

# 2026-12-14 - Norm ablations (no norm + post-norm substitution)
- Configs: 
defaults, TF32+compile, lr 1e-3, 5k steps (warmup 100), no norm
defaults, TF32+compile, lr 1e-3, 5k steps (warmup 100), post norm
- Change / Why: evaluating the effect of our pre-norms by removing them or replacing them with post-norms
- Results/Learned: 

No norm: at 1e-3, it trains with one large spike around step 600 and ends about level with baseline (1.673 vs 1.662); at 3e-3, it has a starting loss of 17.2 and diverges to NaN by step 210, while the normed model trains fine. The norms' main contribution is stability.

Post norm: 

Nearly identical to pre-norm at 4 layers and 1e-3, slightly behind (1.701 vs 1.662); the effect would grow with depth.

# 2026-12-15 - NoPE (RoPE ablation)
- Config: defaults, TF32+compile, lr 1e-3, 5k steps (warmup 100), NoPE
- Change / Why: evaluating the effect of RoPE vs. NoPE (RoPE ablation)
- Results/Learned:
The final gap between NoPE and RoPE is +0.10. At 1k steps the gap is +0.2, and narrows because with NoPE subsequent steps allow attention to build a rough idea of positions just from causal mask data. 
![nope](assets/no_rope_comparison.png)

# 2026-12-17 - SiLU (SwiGLU ablation)
- Config: defaults, SiLU, d_ff 2048, 5k steps (warmup 100), lr 1e-3, TF32+compile
- Change / Why: evaluation the effect of SiLU (ffn no gate) vs. SwiGLU
- Results/Learned: A final gap between SwiGLU and SiLU is +0.05. A clear gap early (about 0.1 around step 1000) that narrows to a small, steady one at the end. The 0.05 gap is real but modest. 
![silu](assets/no_swiglu_comparison)

# 2026-12-18 - OWT 40k training + generation
- Config (training): defaults, 40k steps (warmup 2k), TF32+compile, lr 1e-3, vocab_size 32000
- Change / Why: Measuring OWT vs. TinyStories output quality
- Results: 4.18 val loss, trained in 2.5 hours (~36k tok/s). Underfit- val loss would have dropped futher if ran at ideal step count (~110k)
- Sample (40k steps, val loss 4.18, temp 0.8, top-p 0.9)
```text
Prompt:The city council voted on Tuesday to
Response: create a new plan, and the council voted on Wednesday to allow the city council to vote on a new plan in the wake of the construction of a new projects.

As the deadline for the general election, the city council voted on Tuesday to allow the city to adopt a new plan to build an infrastructure project in the city to expand the city to a more “technology and social transformations” to replace the existing park space.

The council voted on Tuesday to begin a new development in which the city will vote on a new plan, as well as plans for new public housing units for the new public-private partnership.

The city of Winnipeg, which has proposed a new plan to build a new plan for the city, will open the public space in 11 to 15 years for another new plan, complete with the proposed plans for a new bridge, which will then be built in the current water and will be used to build a new bridge.

The new proposal will transform the project, which would expand the existing bridge, it said.

"It will create a new building to create an arena to transform the city's central infrastructure development into a new community, we're already working on a new project and we want to take a more stage of the project, and this will be a step forward and a step forward," said Transfers.

"It will be a new development and a new development for development and development, while we're excited to see it again in the new area, and it will be a new development for the new construction and development."

The plan would be a five-year, $8.5-billion project, the city's plan to build the new system.

The development will also be part of a plan to create the new project.

The city will be working with two new development teams in the city and to build a new construction site in the future.

The plan will be aimed at the construction and development of new connections between the new tower and the new bridge.

The new plan will connect the new bridge between the existing bridge and the new bridge.

A new plan will be to build the new bridge which will give rise to the new bridge over the bridge as well as the new bridge, according to a new plan.

The new bridge would connect the bridge and connect the new bridge at a new bridge, the plan will install new bridge and access
```
- Learned: 
Training: OWT's loss is higher mainly because the data is more diverse (OWT 4.18, TinyStories 1.41), and that the per-token numbers aren't strictly comparable across tokenizers. 
Generation: The fluency is mostly grammatical, but it doesn't carry meaning across sentences and falls into repetitive loops with many of the same phrases. The quality is worse because the dataset is more diverse and hard to predict. The same small model and budget can't capture it (it was also undertrained; ideal step count for OWT is ~110k)
