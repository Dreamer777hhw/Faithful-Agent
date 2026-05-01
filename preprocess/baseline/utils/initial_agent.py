from datetime import timedelta

def init_agent(args, device, flag, modelName=None):
    
    from accelerate import Accelerator
    from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(InitProcessGroupKwargs(timeout=timedelta(minutes=40)), kwargs_handlers=[ddp_kwargs])
    if "OS_Atlas" in modelName:
        from OS_ATLAS import OS_ATLAS_Agent
        agent = OS_ATLAS_Agent(device=device, 
                              accelerator=accelerator, 
                              policy_lm=args.model_path)
    elif "UI-TARS" in modelName:
        from UI_TARS import UI_TARS_Agent
        agent = UI_TARS_Agent(device=device, 
                              accelerator=accelerator, 
                              policy_lm=args.model_path)
    elif "GUI-R1" in modelName:
        from GUI_R1 import GUI_R1_Agent
        agent = GUI_R1_Agent(device=device, 
                              accelerator=accelerator, 
                              policy_lm=args.model_path)
    elif "Agent-CPM" in modelName:
        from AgentCPM import AgentCPM_GUI_Agent
        agent = AgentCPM_GUI_Agent(device=device,
                                   accelerator=accelerator,
                                   policy_lm=args.model_path)
    elif "Aguvis" in modelName:
        from Aguvis import Aguvis_Agent
        agent = Aguvis_Agent(device=device,
                                   accelerator=accelerator,
                                   policy_lm=args.model_path)
    elif "OS_Genesis" in modelName:
        from OS_Genesis import OS_Genesis_Agent
        agent = OS_Genesis_Agent(device=device,
                                   accelerator=accelerator,
                                   policy_lm=args.model_path)
    elif "GUI_Odyssey" in modelName:
        from GUI_Odyssey import GUI_Odyssey_Agent
        agent = GUI_Odyssey_Agent(device=device,
                                   accelerator=accelerator,
                                   policy_lm=args.model_path)
    elif "GUI-Owl" in modelName or "Qwen2.5" in modelName or "Qwen2_5" in modelName:
        from GUI_OWL import GUI_OWL_Agent
        agent = GUI_OWL_Agent(device=device,
                                   accelerator=accelerator,
                                   policy_lm=args.model_path)
    elif "edit" in modelName:
        from Qwen_edit import QwenEditModel
        agent = QwenEditModel(device=device,
                              policy_lm=args.model_path)
    elif "GPT-5" in modelName:
        from GPT_5 import GPT_5_Agent
        agent = GPT_5_Agent()
    elif "GLM-4-5-V" in modelName:
        from GLM_4_5_V import GLM_4_5_V_Agent
        agent = GLM_4_5_V_Agent()
    elif "Gemini-3-Pro" in modelName:
        from Gemini_3_pro import GEMINI_3_PRO_AGENT
        agent = GEMINI_3_PRO_AGENT()

    elif "Claude-4-Sonnet" in modelName:
        from Claude_4_Sonnet import CLAUDE_4_SONNET_AGENT
        agent = CLAUDE_4_SONNET_AGENT()
    else:
        # 如果模型名称不匹配任何已知类型，抛出错误
        raise ValueError(f"Unknown model name: {modelName}. Please check the model name or add support for it in initial_agent.py")
        
    if flag:
        agent.model = agent._load_model()
        agent.model = accelerator.prepare(agent.model)
    return agent