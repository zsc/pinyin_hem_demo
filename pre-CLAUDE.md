gemma 模型因为是开源的，所以可以拿到 topk。写一个通过 ollama 调用 gemma:1b 的 demo。它的起始种子是 6000 多个中文常用字（它们逐渐会长成为一些前缀），然后选一个子集，对这个子集里每一个前缀通过 topk （k=1,2）选出一大堆补全（不一定完全的词组），这些词组会送给 gemma:1b 和一些 cloud 模型来标出汉语拼音，只在一个单独文本区显示收集那些vote不能一致的并定期落盘。一个前缀如果刚产出一个 vote 不同的，会有更有概率下一轮被选中。
将以上变成 gemini-cli/codex 能用的 python+html SPEC markdown。
