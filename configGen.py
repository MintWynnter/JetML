def configGen(seeds, lrs, opts, regs, scalers):
    combinations = []
    for seed in seeds:
        for lr in lrs:
            for opt in opts:
                for reg in regs:
                    for scaler in scalers:
                        d = {
                            "seed": seed,
                            "lr": lr,
                            "opt": opt,
                            "reg": reg,
                            "scaler": scaler
                        }
                        combinations.append(d)


    return combinations