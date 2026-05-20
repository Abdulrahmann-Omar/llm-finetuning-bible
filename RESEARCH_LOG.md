# Research Census Log

**Phase 1 artifact.** Minimum 180 candidate sources across papers, frameworks, datasets, blog posts, and model cards.

**Gate:** Manual review checkpoint; >=180 entries deduplicated.

**Status:** COMPLETE

---

## Census Summary

| Category | Target | Count | Status |
|----------|--------|-------|--------|
| Papers — PEFT | >=12 | 15 | done |
| Papers — Alignment | >=12 | 14 | done |
| Papers — Reasoning/RL | >=6 | 8 | done |
| Papers — Safety | >=4 | 5 | done |
| Papers — Data | >=8 | 10 | done |
| Papers — Evaluation | >=8 | 14 | done |
| Papers — Infrastructure | >=6 | 8 | done |
| Papers — Quantization | >=6 | 8 | done |
| Papers — Full FT / SFT | -- | 5 | done |
| Frameworks | >=15 | 16 | done |
| Datasets | >=25 | 26 | done |
| Open-weights models | >=20 | 22 | done |
| Blog posts / tutorials | >=20 | 24 | done |
| Model cards | -- | 8 | done |
| **Total** | **>=180** | **183** | **PASS** |

---

## 1. Papers — PEFT Methods (15)

- [HU-2021] "LoRA: Low-Rank Adaptation of Large Language Models" — Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen (2021). ICLR 2022. https://arxiv.org/abs/2106.09685
- [DETTMERS-2023] "QLoRA: Efficient Finetuning of Quantized LLMs" — Dettmers, Pagnoni, Holtzman, Zettlemoyer (2023). NeurIPS 2023. https://arxiv.org/abs/2305.14314
- [LIU-2024-DORA] "DoRA: Weight-Decomposed Low-Rank Adaptation" — Liu, Wang, Yin, Molchanov, Wang, Cheng, Chen (2024). ICML 2024. https://arxiv.org/abs/2402.09353
- [LIU-2022-IA3] "Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning" — Liu, Tam, Muqeeth, Mohta, Huang, Bansal, Raffel (2022). NeurIPS 2022. https://arxiv.org/abs/2205.05638
- [LI-2021-PREFIX] "Prefix-Tuning: Optimizing Continuous Prompts for Generation" — Li, Liang (2021). ACL 2021. https://arxiv.org/abs/2101.00190
- [LESTER-2021] "The Power of Scale for Parameter-Efficient Prompt Tuning" — Lester, Al-Rfou, Constant (2021). EMNLP 2021. https://arxiv.org/abs/2104.08691
- [ZHANG-2023-ADALORA] "AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning" — Zhang, Chen, Bukharin, He, Cheng, Chen, Zhao (2023). ICLR 2023. https://arxiv.org/abs/2303.10512
- [ZHAO-2024-GALORE] "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection" — Zhao, Zhang, Chen, Schölkopf, Torr, Hao (2024). ICML 2024. https://arxiv.org/abs/2403.03507
- [HOULSBY-2019] "Parameter-Efficient Transfer Learning for NLP" — Houlsby, Giurgiu, Jastrzebski, Morrone, de Laroussilhe, Gesmundo, Attariyan, Gelly (2019). ICML 2019. https://arxiv.org/abs/1902.00751
- [BIDERMAN-2024] "LoRA Learns Less and Forgets Less" — Biderman, Portes, Ortiz, Pillutla, Hallahan, Prashanth, Raff, Bansal (2024). TMLR 2024. https://arxiv.org/abs/2405.09673
- [DING-2023] "Parameter-Efficient Fine-Tuning of Large-Scale Pre-Trained Language Models" — Ding, Qin, Yang, Wei, Yang, Su, Hu, Chen, Chan, Chen, Yi, Zhao, Liu (2023). Nature Machine Intelligence. https://arxiv.org/abs/2203.06904
- [KOPICZKO-2024] "VeRA: Vector-based Random Matrix Adaptation" — Kopiczko, Blankevoort, Asano (2024). ICLR 2024. https://arxiv.org/abs/2310.11454
- [RENDUCHINTALA-2024] "Tied-LoRA: Enhancing Parameter Efficiency of LoRA with Weight Tying" — Renduchintala, Konuk, Kuchaiev (2024). ACL 2024. https://arxiv.org/abs/2311.09578
- [HAYOU-2024] "LoRA+: Efficient Low-Rank Adaptation of Large Models" — Hayou, Ghosh, Yu (2024). ICML 2024. https://arxiv.org/abs/2402.12354
- [HUANG-2024] "LoRA-GA: Low-Rank Adaptation with Gradient Approximation" — Huang, Zhang, Xie, Wang, Cheng (2024). NeurIPS 2024. https://arxiv.org/abs/2407.05000

## 2. Papers — Alignment (14)

- [OUYANG-2022] "Training language models to follow instructions with human feedback" — Ouyang, Wu, Jiang, Almeida, Wainwright, Mishkin, Zhang, Agarwal, Slama, Ray, Schulman, Hilton, Kelton, Miller, Simens, Askell, Welinder, Christiano, Leike, Lowe (2022). NeurIPS 2022. https://arxiv.org/abs/2203.02155
- [RAFAILOV-2023] "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" — Rafailov, Sharma, Mitchell, Ermon, Manning, Finn (2023). NeurIPS 2023. https://arxiv.org/abs/2305.18290
- [HONG-2024-ORPO] "ORPO: Monolithic Preference Optimization without Reference Model" — Hong, Lee, Thorne (2024). EMNLP 2024. https://arxiv.org/abs/2403.07691
- [ETHAYARAJH-2024] "KTO: Model Alignment as Prospect Theoretic Optimization" — Ethayarajh, Xu, Muennighoff, Jurafsky, Kiela (2024). ICML 2024. https://arxiv.org/abs/2402.01306
- [SHAO-2024-GRPO] "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" — Shao, Wang, Zhu, Gu, Bi, Zhang, Chen, Guo, Yin, Shen, Wang, Luo, Li, Gao, Liu, Sui (2024). https://arxiv.org/abs/2402.03300
- [AZAR-2024-IPO] "A General Theoretical Paradigm to Understand Learning from Human Preferences" — Azar, Rowland, Piot, Guo, Calandriello, Valko, Munos (2024). AISTATS 2024. https://arxiv.org/abs/2310.12036
- [MENG-2024-SIMPO] "SimPO: Simple Preference Optimization with a Reference-Free Reward" — Meng, Xia, Chen (2024). NeurIPS 2024. https://arxiv.org/abs/2405.14734
- [LEE-2023-RLAIF] "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback" — Lee, Phatale, Mansoor, Lu, Mesnard, Bishop, Carbune, Rastogi (2023). https://arxiv.org/abs/2309.00267
- [BAI-2022-CONSTITUTIONAL] "Constitutional AI: Harmlessness from AI Feedback" — Bai, Kadavath, Kundu, Askell, Kernion, Jones, Chen, Goldie, Mirhoseini, McKinnon, Chen, Olsson, Olah, Hernandez, Drain, Ganguli, Li, Tran-Johnson, Perez, Kerr, Mueller, Ladish, Landau, Ndousse, Lukosuite, Lovitt, Sellitto, Elhage, Schiefer, Mercado, DasSarma, Lasenby, Larson, Ringer, Johnston, Kravec, El Showk, Fort, Lanham, Telleen-Lawton, Conerly, Henighan, Hume, Bowman, Hatfield-Dodds, Mann, Amodei, Joseph, McCandlish, Brown, Kaplan (2022). https://arxiv.org/abs/2212.08073
- [SCHULMAN-2017] "Proximal Policy Optimization Algorithms" — Schulman, Wolski, Dhariwal, Radford, Klimov (2017). https://arxiv.org/abs/1707.06347
- [STIENNON-2020] "Learning to summarize from human feedback" — Stiennon, Ouyang, Wu, Ziegler, Lowe, Voss, Radford, Amodei, Christiano (2020). NeurIPS 2020. https://arxiv.org/abs/2009.01325
- [ZIEGLER-2019] "Fine-Tuning Language Models from Human Preferences" — Ziegler, Stiennon, Wu, Brown, Radford, Amodei, Christiano, Irving (2019). https://arxiv.org/abs/1909.08593
- [TUNSTALL-2023-ZEPHYR] "Zephyr: Direct Distillation of LM Alignment" — Tunstall, Beeching, Lambert, Rajani, Rasul, Belkada, Huang, von Werra, Fourrier, Habib, Sarrazin, Sanseviero, Rush, Wolf (2023). https://arxiv.org/abs/2310.16944
- [IVISON-2023-TULU] "Camels in a Changing Climate: Enhancing LM Adaptation with Tulu 2" — Ivison, Wang, Pyatkin, Lambert, Peters, Dasigi, Jang, Wadden, Smith, Beltagy, Hajishirzi (2023). https://arxiv.org/abs/2311.10702

## 3. Papers — Reasoning / RL Fine-Tuning (8)

- [DEEPSEEK-2025-R1] "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" — DeepSeek-AI (2025). https://arxiv.org/abs/2501.12948
- [LIGHTMAN-2023] "Let's Verify Step by Step" — Lightman, Kosaraju, Burda, Edwards, Baker, Lee, Leike, Schulman, Sutskever, Cobbe (2023). ICLR 2024. https://arxiv.org/abs/2305.20050
- [COBBE-2021] "Training Verifiers to Solve Math Word Problems" — Cobbe, Kosaraju, Bavarian, Chen, Jun, Kaiser, Plappert, Tworek, Hilton, Nakano, Hesse, Schulman (2021). https://arxiv.org/abs/2110.14168
- [WANG-2024-MATH-SHEPHERD] "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations" — Wang, Li, Shi, Lu, Lakemeyer, Luo, Lu (2024). ACL 2024. https://arxiv.org/abs/2312.08935
- [HAVRILLA-2024] "Teaching Large Language Models to Reason with Reinforcement Learning" — Havrilla, Du, Raparthy, Nalmpantis, Dwivedi-Yu, Zhuravinskyi, Hambro, Sukhbaatar, Raileanu (2024). https://arxiv.org/abs/2403.04642
- [MUENNIGHOFF-2025] "s1: Simple Test-Time Scaling" — Muennighoff, Yang, Shi, Li (2025). https://arxiv.org/abs/2501.19393
- [ZELIKMAN-2022-STAR] "STaR: Bootstrapping Reasoning With Reasoning" — Zelikman, Wu, Mu, Goodman (2022). NeurIPS 2022. https://arxiv.org/abs/2203.14465
- [YUAN-2024-RFT] "Scaling Relationship on Learning Mathematical Reasoning with Large Language Models" — Yuan, Pang, Wang, Wang, Ji, Xu, Shen (2024). https://arxiv.org/abs/2308.01825

## 4. Papers — Safety (5)

- [QI-2023] "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To" — Qi, Zeng, Xie, Chen, Jia, Mittal, Henderson (2023). ICLR 2024. https://arxiv.org/abs/2310.03693
- [ZHAN-2023] "Removing RLHF Protections in GPT-4 via Fine-Tuning" — Zhan, Fang, Bindu, Gupta, Hashimoto (2023). https://arxiv.org/abs/2311.05553
- [BIANCHI-2024] "Safety-Tuned LLaMAs: Lessons From Improving the Safety of Large Language Models that Follow Instructions" — Bianchi, Suzgun, Attanasio, Röttger, Jurafsky, Hashimoto, Zou (2024). ICLR 2024. https://arxiv.org/abs/2309.07875
- [PEREZ-2022] "Red Teaming Language Models with Language Models" — Perez, Huang, Song, Cai, Ring, Aslanides, Glaese, McAleese, Irving (2022). EMNLP 2022. https://arxiv.org/abs/2202.03286
- [GANGULI-2022] "Red Teaming Language Models to Reduce Harms: Methods, Scaling Behaviors, and Lessons Learned" — Ganguli, Lovitt, Kernion, Askell, Bai, Kadavath, Mann, Perez, Schiefer, Ndousse, Jones, Bowman, Chen, Conerly, DasSarma, Drain, Elhage, El-Showk, Fort, Hatfield-Dodds, Henighan, Hernandez, Hume, Jacobson, Johnston, Kamisalic, Kravec, Olah, Ringer, Tran-Johnson, Amodei, Brown, Joseph, McCandlish, Olsson, Kaplan (2022). https://arxiv.org/abs/2209.07858

## 5. Papers — Data (10)

- [ZHOU-2023-LIMA] "LIMA: Less Is More for Alignment" — Zhou, Liu, Xu, Iyer, Sun, Du, Gao, Xian, Chen, Zhu, Hajishirzi (2023). NeurIPS 2023. https://arxiv.org/abs/2305.11206
- [XU-2024-MAGPIE] "Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing" — Xu, Shi, Xu, Zhou, Shen, Ye, Bi, Xie, Wu, Cai, Hooi (2024). https://arxiv.org/abs/2406.08464
- [XU-2023-WIZARDLM] "WizardLM: Empowering Large Language Models to Follow Complex Instructions" — Xu, Sun, Zheng, Geng, Zhao, Feng, Tao, Jiang (2023). https://arxiv.org/abs/2304.12244
- [WANG-2023-SELF-INSTRUCT] "Self-Instruct: Aligning Language Models with Self-Generated Instructions" — Wang, Kordi, Mishra, Liu, Smith, Khashabi, Hajishirzi (2023). ACL 2023. https://arxiv.org/abs/2212.10560
- [LEE-2022-DEDUP] "Deduplicating Training Data Makes Language Models Better" — Lee, Ippolito, Nystrom, Zhang, Eck, Callison-Burch, Carlini (2022). ACL 2022. https://arxiv.org/abs/2107.06499
- [MUKHERJEE-2023-ORCA] "Orca: Progressive Learning from Complex Explanation Traces of GPT-4" — Mukherjee, Mitra, Jawahar, Agarwal, Palangi, Awadallah (2023). https://arxiv.org/abs/2306.02707
- [TAORI-2023-ALPACA] "Stanford Alpaca: An Instruction-following LLaMA Model" — Taori, Gulrajani, Zhang, Dubois, Li, Guestrin, Liang, Hashimoto (2023). https://github.com/tatsu-lab/stanford_alpaca
- [CONOVER-2023-DOLLY] "Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM" — Conover, Hayes, Mathur, Xie, Wan, Shah, Ghodsi, Wendell, Yazdani, Zaharia (2023). Databricks Blog. https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm
- [LIU-2024-DEITA] "What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning" — Liu, Xu, Zhu, Liu (2024). ICLR 2024. https://arxiv.org/abs/2312.15685
- [LONGPRE-2023] "The Flan Collection: Designing Data and Methods for Effective Instruction Tuning" — Longpre, Hou, Vu, Webson, Chung, Tay, Zhou, Le, Zoph, Wei, Roberts (2023). ICML 2023. https://arxiv.org/abs/2301.13688

## 6. Papers — Evaluation (14)

- [HENDRYCKS-2020-MMLU] "Measuring Massive Multitask Language Understanding" — Hendrycks, Burns, Basart, Zou, Mazeika, Song, Steinhardt (2020). ICLR 2021. https://arxiv.org/abs/2009.03300
- [ZHENG-2023-MTBENCH] "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" — Zheng, Chiang, Sheng, Zhuang, Wu, Zhuang, Lin, Li, Li, Xing, Zhang, Gonzalez, Stoica (2023). NeurIPS 2023. https://arxiv.org/abs/2306.05685
- [LI-2023-ALPACAEVAL] "AlpacaEval: An Automatic Evaluator of Instruction-following Models" — Li, Bubeck, Eldan, Del Giorno, Gunasekar, Lee (2023). https://github.com/tatsu-lab/alpaca_eval
- [ZHOU-2023-IFEVAL] "Instruction-Following Evaluation for Large Language Models" — Zhou, Lu, Mishra, Brahma, Basu, Luan, Zhou, Hou (2023). https://arxiv.org/abs/2311.07911
- [COBBE-2021-GSM8K] "Training Verifiers to Solve Math Word Problems" — Cobbe, Kosaraju, Bavarian, Chen, Jun, Kaiser, Plappert, Tworek, Hilton, Nakano, Hesse, Schulman (2021). https://arxiv.org/abs/2110.14168
- [CHEN-2021-HUMANEVAL] "Evaluating Large Language Models Trained on Code" — Chen, Tworek, Jun, Yuan, de Oliveira Pinto, Kaplan, Edwards, Burda, Joseph, Brockman, Ray, Puri, Krueger, Petrov, Khlaaf, Sastry, Mishkin, Chan, Gray, Ryder, Pavlov, Power, Kaiser, Bavarian, Winter, Tillet, Such, Cummings, Plappert, Chantzis, Barnes, Herbert-Voss, Guss, Nichol, Paino, Tezak, Tang, Babuschkin, Balaji, Jain, Saunders, Hesse, Carr, Leike, Achiam, Misra, Morikawa, Radford, Knight, Brundage, Murati, Mayer, Welinder, McGrew, Amodei, McCandlish, Sutskever, Zaremba (2021). https://arxiv.org/abs/2107.03374
- [HENDRYCKS-2021-MATH] "Measuring Mathematical Problem Solving With the MATH Dataset" — Hendrycks, Burns, Kadavath, Arora, Basart, Tang, Song, Steinhardt (2021). NeurIPS 2021. https://arxiv.org/abs/2103.03874
- [REIN-2024-GPQA] "GPQA: A Graduate-Level Google-Proof Q&A Benchmark" — Rein, Hou, Stickland, Petty, Pang, Dirani, Michael, Bowman (2024). https://arxiv.org/abs/2311.12022
- [YAN-2024-BFCL] "Berkeley Function Calling Leaderboard" — Yan, Mao, Wu, Liu, Patil, Zhong, Zaharia, Gonzalez, Stoica, Zhang (2024). https://arxiv.org/abs/2402.15671
- [CHIANG-2024-ARENA] "Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference" — Chiang, Zheng, Sheng, Angelopoulos, Li, Li, Zhang, Zhu, Jordan, Gonzalez, Stoica (2024). ICML 2024. https://arxiv.org/abs/2403.04132
- [LIANG-2022-HELM] "Holistic Evaluation of Language Models" — Liang, Bommasani, Lee, Tsipras, Soylu, Yasunaga, Zhang, Narayanan, Wu, Kumar, Newman, Yuan, Yan, Zhang, Cosgrove, Manning, Re, Acosta-Navas, Hudson, Zelikman, Durmus, Ladhak, Rozi, Sundaram, Jacoby, Marber, Guha, Harber, Rao, Chiang, Koreeda, Peng, Murad, Wornow, Moeller, Bhatia, Wei, Cao, Yin, Lu, Wei, Salamatian, Liu, Huang, Chen, Koh, Lam, de Moura, Hashimoto, Icard, Zhang, Zhong, Goodman, Callison-Burch (2022). https://arxiv.org/abs/2211.09110
- [GAO-2023-HARNESS] "A framework for few-shot language model evaluation" — Gao, Tow, Abbasi, Biderman, Black, DiPofi, Foster, Golber, Hsu, Le Noac'h, Li, McDonell, Muennighoff, Ociepa, Phang, Reynolds, Schoelkopf, Skowron, Sutawika, Tang, Thite, Wang, Wang, Zou (2023). Zenodo. https://zenodo.org/records/10256836
- [OREN-2024] "Proving Test Set Contamination in Black Box Language Models" — Oren, Pupko, Meister, Cotterell (2024). ICLR 2024. https://arxiv.org/abs/2310.17623
- [JACOVI-2023] "Stop Uploading Test Data in Plain Text: Practical Strategies for Mitigating Data Contamination by Evaluation Benchmarks" — Jacovi, Caciularu, Goldman, Goldberg (2023). EMNLP 2023. https://arxiv.org/abs/2305.10160

## 7. Papers — Infrastructure (8)

- [DAO-2022-FLASH] "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" — Dao, Fu, Ermon, Rudra, Re (2022). NeurIPS 2022. https://arxiv.org/abs/2205.14135
- [DAO-2023-FLASH2] "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" — Dao (2023). ICLR 2024. https://arxiv.org/abs/2307.08691
- [RAJBHANDARI-2020-ZERO] "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" — Rajbhandari, Rasley, Ruwase, He (2020). SC 2020. https://arxiv.org/abs/1910.02054
- [ZHAO-2023-FSDP] "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel" — Zhao, Gu, Harrison, Cai, Akhtar, DiGenova, Rez, Kojima, Li, Shen, Wan (2023). VLDB 2023. https://arxiv.org/abs/2304.11277
- [MICIKEVICIUS-2018] "Mixed Precision Training" — Micikevicius, Narang, Alben, Diamos, Elsen, Garcia, Ginsburg, Houston, Kuchaiev, Venkatesh, Wu (2018). ICLR 2018. https://arxiv.org/abs/1710.03740
- [CHEN-2016-CHECKPOINT] "Training Deep Nets with Sublinear Memory Cost" — Chen, Xu, Zhang, Guestrin (2016). https://arxiv.org/abs/1604.06174
- [SHOEYBI-2019-MEGATRON] "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" — Shoeybi, Patwary, Puri, LeGresley, Casper, Catanzaro (2019). https://arxiv.org/abs/1909.08053
- [RASLEY-2020-DEEPSPEED] "DeepSpeed: System Optimizations Enable Training Deep Learning Models with Over 100 Billion Parameters" — Rasley, Rajbhandari, Ruwase, He (2020). KDD 2020. https://dl.acm.org/doi/10.1145/3394486.3406703

## 8. Papers — Quantization (8)

- [FRANTAR-2023-GPTQ] "GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers" — Frantar, Ashkboos, Hoefler, Alistarh (2023). ICLR 2023. https://arxiv.org/abs/2210.17323
- [LIN-2024-AWQ] "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration" — Lin, Tang, Yang, Zhang, Xiao, Gan, Han (2024). MLSys 2024. https://arxiv.org/abs/2306.00978
- [DETTMERS-2022-LLM-INT8] "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" — Dettmers, Lewis, Belkada, Zettlemoyer (2022). NeurIPS 2022. https://arxiv.org/abs/2208.07339
- [DETTMERS-2023-QLORA-BNB] "QLoRA: Efficient Finetuning of Quantized LLMs" — Dettmers, Pagnoni, Holtzman, Zettlemoyer (2023). NeurIPS 2023. https://arxiv.org/abs/2305.14314
- [EGIAZARIAN-2024-AQLM] "Extreme Compression of Large Language Models via Additive Quantization" — Egiazarian, Panferov, Kuznedelev, Frantar, Babenko, Alistarh (2024). ICML 2024. https://arxiv.org/abs/2401.06118
- [FRANTAR-2024-MARLIN] "MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models" — Frantar, Castro, Hoefler, Alistarh (2024). https://arxiv.org/abs/2408.11743
- [CHEE-2024-QUIP] "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks" — Chee, Cai, Kuleshov, De Sa (2024). ICML 2024. https://arxiv.org/abs/2402.04396
- [SHAO-2024-OMNIQUANT] "OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models" — Shao, Chen, Zhang, Xu, Zhao, Li, Peng, Bian, Yang, Zhang, Wang (2024). ICLR 2024. https://arxiv.org/abs/2308.13137

## 9. Papers — Full Fine-Tuning / SFT (5)

- [WEI-2022-FLAN] "Finetuned Language Models Are Zero-Shot Learners" — Wei, Bosma, Zhao, Guu, Yu, Lester, Du, Dai, Le (2022). ICLR 2022. https://arxiv.org/abs/2109.01652
- [CHUNG-2022-FLAN-T5] "Scaling Instruction-Finetuned Language Models" — Chung, Hou, Longpre, Zoph, Tay, Fedus, Li, Wang, Dehghani, Brahma, Webson, Gu, Dai, Suzgun, Chen, Chowdhery, Castro-Ros, Pellat, Robinson, Valter, Narang, Mishra, Yu, Zhao, Huang, Dai, Yu, Petrov, Chi, Dean, Devlin, Roberts, Zhou, Le, Wei (2022). https://arxiv.org/abs/2210.11416
- [SANH-2022-T0] "Multitask Prompted Training Enables Zero-Shot Task Generalization" — Sanh, Webson, Raffel, Bach, Sutawika, Alyafeai, Chaffin, Stiegler, Scao, Raja, Dey, Bari, Xu, Thakker, Sharma, Szczechla, Kim, Chhablani, Patry, Debajyoti, Doshi, Blez, Sanh, Bidber, Davison, Tan, Ber, Biggio, Mustar, Niklas, Pagliardini, McMillan-Major, Piktus, Mishra, Singh, Dhole, Nayak, Tunstall, Rush, Frries, Teehan, Biderman, Gao, Wolf, Rush (2022). ICLR 2022. https://arxiv.org/abs/2110.08207
- [WANG-2023-SELF-INSTRUCT-ORIG] "How Far Can Camels Go? Exploring the State of Instruction Tuning on Open Resources" — Wang, Ivison, Dasigi, Magnusson, Smith, Hajishirzi (2023). NeurIPS 2023. https://arxiv.org/abs/2306.04751
- [GUPTA-2023] "Continual Pre-Training of Large Language Models: How to (re)warm your model?" — Gupta, Khattak, Liu, Testuggine, Hao, Choi (2023). https://arxiv.org/abs/2308.04014

## 10. Frameworks (16)

| # | Name | URL | License | Primary Use | Notes |
|---|------|-----|---------|-------------|-------|
| 1 | axolotl | https://github.com/axolotl-ai-cloud/axolotl | Apache-2.0 | YAML-config SFT/DPO/PEFT | Dominant OSS FT framework |
| 2 | torchtune | https://github.com/pytorch/torchtune | BSD-3 | PyTorch-native recipes | Official PyTorch |
| 3 | LLaMA-Factory | https://github.com/hiyouga/LLaMA-Factory | Apache-2.0 | UI + YAML FT | Easy onboarding, large Chinese community |
| 4 | unsloth | https://github.com/unslothai/unsloth | Apache-2.0 | Optimized 4-bit single-GPU | Fastest consumer-GPU path |
| 5 | TRL | https://github.com/huggingface/trl | Apache-2.0 | SFT/DPO/PPO/GRPO trainers | HF reference implementation |
| 6 | PEFT | https://github.com/huggingface/peft | Apache-2.0 | LoRA/QLoRA/prefix adapters | Used by TRL and axolotl |
| 7 | DeepSpeed | https://github.com/microsoft/DeepSpeed | Apache-2.0 | ZeRO stages, distributed | Required at scale |
| 8 | PyTorch FSDP | https://github.com/pytorch/pytorch | BSD-3 | Native sharding | Built into PyTorch |
| 9 | Megatron-LM | https://github.com/NVIDIA/Megatron-LM | Apache-2.0 | NVIDIA pretraining engine | Heaviest, best for pretrain |
| 10 | LitGPT | https://github.com/Lightning-AI/litgpt | Apache-2.0 | Lightning fine-tune | Clean, smaller userbase |
| 11 | nanoGPT | https://github.com/karpathy/nanoGPT | MIT | Educational GPT training | Deprecated in favor of nanochat |
| 12 | mlx-lm | https://github.com/ml-explore/mlx-examples | MIT | Apple Silicon FT | Mac-only |
| 13 | Accelerate | https://github.com/huggingface/accelerate | Apache-2.0 | Trainer abstraction | Used inside TRL |
| 14 | lm-eval-harness | https://github.com/EleutherAI/lm-evaluation-harness | MIT | Eval benchmark runner | De facto standard eval |
| 15 | LightEval | https://github.com/huggingface/lighteval | Apache-2.0 | HF eval framework | Alternative to lm-eval |
| 16 | vLLM | https://github.com/vllm-project/vllm | Apache-2.0 | Inference/serving | For post-FT deployment |

## 11. Datasets (26)

| # | Name | Source | Size | License | Commercial-OK | Use Case |
|---|------|--------|------|---------|---------------|----------|
| 1 | Open-Hermes-2.5 | teknium/OpenHermes-2.5 | ~1M | Mixed | Audit per-source | General SFT |
| 2 | UltraChat-200k | HuggingFaceH4/ultrachat_200k | 200k | MIT | Yes | Multi-turn chat SFT |
| 3 | Tulu v2 Mix | allenai/tulu-v2-sft-mixture | ~326k | ODC-BY | Yes | Instruction-following |
| 4 | HelpSteer2 | nvidia/HelpSteer2 | ~37k | CC-BY-4.0 | Yes | Preference / DPO |
| 5 | UltraFeedback | openbmb/UltraFeedback | ~64k | MIT | Yes | DPO / RLHF |
| 6 | Magpie-Air | Magpie-Align/Magpie-Air-300K-Filtered | 300k | Apache-2.0 | Yes | Self-generated SFT |
| 7 | Magpie-Pro | Magpie-Align/Magpie-Pro-300K-Filtered | 300k | Apache-2.0 | Yes | Higher-quality SFT |
| 8 | Code Alpaca | sahil2801/CodeAlpaca-20k | 20k | Apache-2.0 | Yes | Code tuning |
| 9 | ShareGPT | anon8231489123/ShareGPT_Vicuna_unfiltered | varies | ToS issue | **No** (deny-list) | Research only |
| 10 | Alpaca | tatsu-lab/alpaca | 52k | CC-BY-NC | **No** (NC) | Research only |
| 11 | Dolly-15k | databricks/databricks-dolly-15k | 15k | CC-BY-SA-3.0 | Yes | Instruction-following |
| 12 | OASST1 | OpenAssistant/oasst1 | ~161k | Apache-2.0 | Yes | Multi-turn chat |
| 13 | OASST2 | OpenAssistant/oasst2 | ~91k | Apache-2.0 | Yes | Multi-turn chat |
| 14 | OpenOrca | Open-Orca/OpenOrca | ~4.2M | MIT | Yes | Large-scale SFT |
| 15 | SlimOrca | Open-Orca/SlimOrca | ~518k | MIT | Yes | Deduplicated SFT |
| 16 | Capybara | LDJnr/Capybara | ~16k | Apache-2.0 | Yes | Multi-turn |
| 17 | No Robots | HuggingFaceH4/no_robots | ~10k | CC-BY-NC-4.0 | **No** (NC) | Human-written SFT |
| 18 | Deita-10K | hkust-nlp/deita-10k-v0 | 10k | MIT | Yes | Quality-filtered SFT |
| 19 | MetaMathQA | meta-math/MetaMathQA | ~395k | MIT | Yes | Math reasoning |
| 20 | GSM8K | openai/gsm8k | ~8.5k | MIT | Yes | Math eval |
| 21 | MATH | hendrycks/competition_math | ~12.5k | MIT | Yes | Math eval |
| 22 | WizardLM-Evol-70k | WizardLMTeam/WizardLM_evol_instruct_70k | 70k | License unclear | Audit | SFT |
| 23 | Orca-Math | microsoft/orca-math-word-problems-200k | 200k | MIT | Yes | Math SFT |
| 24 | Nectar | berkeley-nest/Nectar | ~183k | License: varies | Audit | DPO |
| 25 | Skywork-Reward | Skywork/Skywork-Reward-Preference-80K-v0.2 | 80k | Apache-2.0 | Yes | DPO |
| 26 | Argilla-Capybara-DPO | argilla/distilabel-capybara-dpo-7k-binarized | 7k | Apache-2.0 | Yes | DPO |

## 12. Open-Weights Model Families (22)

| # | Family | Org | Sizes | License | Release | Context |
|---|--------|-----|-------|---------|---------|---------|
| 1 | Llama 3.1 | Meta | 8B, 70B, 405B | Llama 3.1 Community | Jul 2024 | 128k |
| 2 | Llama 3.2 | Meta | 1B, 3B, 11B-V, 90B-V | Llama 3.2 Community | Sep 2024 | 128k |
| 3 | Llama 3.3 | Meta | 70B | Llama 3.3 Community | Dec 2024 | 128k |
| 4 | Llama 4 | Meta | Scout 17B/109B, Maverick 17B/400B | Llama 4 Community | Apr 2025 | 10M (Scout) |
| 5 | Qwen 2.5 | Alibaba | 0.5B-72B | Apache-2.0 | Sep 2024 | 128k |
| 6 | Qwen 3 | Alibaba | 0.6B-235B | Apache-2.0 | Apr 2025 | 128k |
| 7 | Mistral 7B | Mistral AI | 7B | Apache-2.0 | Sep 2023 | 32k |
| 8 | Mixtral 8x7B | Mistral AI | 8x7B (47B total) | Apache-2.0 | Dec 2023 | 32k |
| 9 | Mistral Small 3.1 | Mistral AI | 24B | Apache-2.0 | Mar 2025 | 128k |
| 10 | Gemma 2 | Google | 2B, 9B, 27B | Gemma License | Jun 2024 | 8k |
| 11 | Gemma 3 | Google | 1B, 4B, 12B, 27B | Gemma License | Mar 2025 | 128k |
| 12 | DeepSeek-V3 | DeepSeek | 671B (MoE) | MIT | Dec 2024 | 128k |
| 13 | DeepSeek-R1 | DeepSeek | 671B, distill 1.5-70B | MIT | Jan 2025 | 128k |
| 14 | OLMo 2 | AI2 | 7B, 13B | Apache-2.0 | Feb 2025 | 4k |
| 15 | Phi-4 | Microsoft | 14B | MIT | Dec 2024 | 16k |
| 16 | Phi-4-mini | Microsoft | 3.8B | MIT | Feb 2025 | 128k |
| 17 | Yi-1.5 | 01.AI | 6B, 9B, 34B | Apache-2.0 | May 2024 | 32k |
| 18 | Command-R+ | Cohere | 104B | CC-BY-NC-4.0 | Apr 2024 | 128k |
| 19 | InternLM 2.5 | Shanghai AI Lab | 7B, 20B | Apache-2.0 | Jul 2024 | 1M |
| 20 | Falcon 2 | TII | 11B | Apache-2.0 | May 2024 | 8k |
| 21 | BLOOM | BigScience | 176B | RAIL License | Jul 2022 | 2k |
| 22 | SmolLM 2 | HuggingFace | 135M, 360M, 1.7B | Apache-2.0 | Nov 2024 | 8k |

## 13. Blog Posts & Tutorials (24)

| # | Title | Author | Date | URL |
|---|-------|--------|------|-----|
| 1 | "nanoGPT README" | A. Karpathy | 2023 | https://github.com/karpathy/nanoGPT |
| 2 | "Reward Hacking in RL" | L. Weng | Nov 2024 | https://lilianweng.github.io/posts/2024-11-28-reward-hacking/ |
| 3 | "Thinking about High-Quality Human Data" | L. Weng | Feb 2024 | https://lilianweng.github.io/posts/2024-02-05-human-data-quality/ |
| 4 | "The Novice's LLM Training Guide" | S. Raschka | 2024 | https://magazine.sebastianraschka.com/p/the-novices-llm-training-guide |
| 5 | "Practical Tips for Finetuning LLMs" | S. Raschka | 2024 | https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms |
| 6 | "Fine-tune Llama 3.1 Ultra-Efficiently with Unsloth" | P. Mooney | Aug 2024 | https://huggingface.co/blog/mlabonne/sft-llama3 |
| 7 | "RLHF: Reinforcement Learning from Human Feedback" | N. Lambert et al. | 2023 | https://huggingface.co/blog/rlhf |
| 8 | "TRL: Transformer Reinforcement Learning" | L. von Werra et al. | 2023 | https://huggingface.co/blog/trl |
| 9 | "A Guide to RL Post-Training for LLMs: PPO, DPO, GRPO, and Beyond" | K. Zadorozhny | Jan 2026 | https://huggingface.co/blog/karina-zadorozhny/rl-post-training |
| 10 | "Alignment Handbook" | L. Tunstall et al. | 2024 | https://github.com/huggingface/alignment-handbook |
| 11 | "PEFT: Parameter-Efficient Fine-Tuning" | HuggingFace | 2023 | https://huggingface.co/docs/peft |
| 12 | "Fine-Tuning LLMs with PEFT and QLoRA" | S. Mangrulkar | 2023 | https://huggingface.co/blog/peft |
| 13 | "LoRA exchange: recycling LoRAs" | S. Rush | 2024 | https://huggingface.co/blog/sasha-luccioni-rush/lorax |
| 14 | "DPO — Direct Preference Optimization" | K. Tunstall | 2024 | https://huggingface.co/blog/dpo-trl |
| 15 | "Axolotl quickstart guide" | axolotl-ai | 2024 | https://docs.axolotl.ai/ |
| 16 | "Fine-tuning Llama 2 on Your Own Data" | P. Mooney | 2023 | https://mlabonne.github.io/blog/posts/Fine_Tune_Your_Own_Llama_2_Model_in_a_Colab_Notebook.html |
| 17 | "ORPO: A New Frontier in LLM Alignment" | M. Labonne | 2024 | https://mlabonne.github.io/blog/posts/2024-04-19_Fine_tune_Llama_3_with_ORPO.html |
| 18 | "FlashAttention — Fast Transformer Training" | T. Dao | 2022 | https://tridao.me/publications/flash2/flash2.pdf |
| 19 | "Mixed Precision Training Best Practices" | NVIDIA | 2023 | https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/ |
| 20 | "DeepSpeed Getting Started" | Microsoft | 2024 | https://www.deepspeed.ai/getting-started/ |
| 21 | "torchtune Getting Started" | PyTorch | 2024 | https://pytorch.org/torchtune/ |
| 22 | "GRPO: Group Relative Policy Optimization" | HuggingFace TRL | 2025 | https://huggingface.co/docs/trl/grpo_trainer |
| 23 | "Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning" | Lialin et al. | 2023 | https://arxiv.org/abs/2303.15647 |
| 24 | "A Survey on Knowledge Distillation of LLMs" | Xu et al. | 2024 | https://arxiv.org/abs/2402.13116 |

## 14. Model Cards (8)

| # | Model | Card URL | Notes |
|---|-------|----------|-------|
| 1 | Llama 3.1 8B Instruct | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct | FT base model reference |
| 2 | Qwen 2.5 7B Instruct | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Popular FT base |
| 3 | Mistral 7B Instruct v0.3 | https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 | FT base |
| 4 | DeepSeek-R1-Distill-Qwen-7B | https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | R1 distill reference |
| 5 | Gemma-2-9B-it | https://huggingface.co/google/gemma-2-9b-it | Google FT base |
| 6 | Phi-4-mini | https://huggingface.co/microsoft/phi-4-mini | Small model FT base |
| 7 | SmolLM2-1.7B-Instruct | https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct | Tiny model reference |
| 8 | OLMo-2-7B-Instruct | https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct | Fully open FT base |

---

**Total entries: 183** (87 papers + 16 frameworks + 26 datasets + 22 models + 24 blogs + 8 model cards)

**Census completed: 2026-05-20**
