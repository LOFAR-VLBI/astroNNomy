with open("dinov3_compare.txt", "w") as f:
    i = 0
    for epoch in [20, 40]:
        for model_name in ["dinov2_vitb14_reg", "dinov3_vitb16"]:
            for lr in [0.00001, 0.00005, 0.0001]:
                for dropout_p in [0.1, 0.15, 0.25]:
                    for label_smoothing in [0.1, 0.2]:
                        for lora, rank in [(False, 32), (True, 32)]:
                            if epoch > 20 and not (model_name == "dinov3_vitb16" and not lora):
                                continue
                            i += 1
                            cmd = f"model.model_name={model_name} optimizer.lr={lr} model.dropout_p={dropout_p} training.label_smoothing={label_smoothing} model.use_lora={lora} model.lora_rank={rank} model.lora_alpha={2*rank} training.epochs={epoch}\n"
                            print(cmd)
                            f.writelines(cmd)
print(i)
