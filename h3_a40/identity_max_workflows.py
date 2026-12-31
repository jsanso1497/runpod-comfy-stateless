"""Three reference-to-still profiles for the existing A40 H3 nodepack."""

PROFILES = [
    dict(file='07_H3_A40_Max_Video_Only.json', kind='video', identity_max=True,
         mode='Video only', mp=3.0, photo_mp=2.0, slots=0, prefix='Max_Video',
         prompt='subject_definitions:\nThe person in <Video 1> is the sole identity reference. Preserve the same facial structure, natural asymmetry, hair, skin tone, physique and visible proportions across the useful views.\n\nCreate a realistic front-facing photograph of that same person, with natural expression, relaxed posture, simple neutral lighting and a plain background. Preserve visible clothing and distinctive features unless the prompt explicitly requests a change. Do not invent details obscured in the reference. No text, numbers or watermarks.'),
    dict(file='08_H3_A40_Max_Photos_Only.json', kind='photos', identity_max=True,
         mode='Photos only', mp=4.0, photo_mp=2.0, slots=9, prefix='Max_Photos',
         prompt='subject_definitions:\nAll active pictures are references of the same person. <Picture 1> is the primary facial identity reference. Use the additional pictures for consistent visible details, alternate angles, hair and body proportions.\n\nCreate a realistic front-facing photograph of this person, with natural expression, relaxed posture, simple neutral lighting and a plain background. Preserve visible clothing and distinctive features unless requested otherwise. Do not invent obscured details or blend different identities. No text, numbers or watermarks.'),
    dict(file='09_H3_A40_Max_Video_And_Photos.json', kind='hybrid', identity_max=True,
         mode='Video + photos', mp=3.0, photo_mp=1.5, slots=6, prefix='Max_Hybrid',
         prompt='subject_definitions:\n<Picture 1> is the primary facial identity reference. <Video 1> and all other active pictures show the same person from additional views. Use them to preserve visible facial structure, natural asymmetry, hair, skin tone, physique and proportions.\n\nCreate a realistic front-facing photograph of this person, with natural expression, relaxed posture, simple neutral lighting and a plain background. Preserve visible clothing and distinctive features unless requested otherwise. Do not invent details obscured in the references. No text, numbers or watermarks.'),
]


def build_identity_max(profile, Graph):
    g = Graph(profile['file'])
    video = profile['kind'] != 'photos'
    slots = profile['slots']
    settings = dict(engine='MiniMax H3', precision='INT8 HQ', mode=profile['mode'],
                    aspect_ratio='2:3', output_megapixels=profile['mp'],
                    photo_cap_megapixels=profile['photo_mp'], reference_size='match',
                    video_strategy='Auto', standard_steps=50, eros_steps=8,
                    protect_background=False)
    g.add(10, 'H3A40Settings', 'QUALITY / A40 MEMORY CONTROLS', 0, 0,
          [('config', 'H3A40_CONFIG')], settings, (470, 420))
    if video:
        video_widgets = dict(file='(none)', enabled=True, start_seconds=0., duration_seconds=5.2,
                             native_video_megapixels=1., keyframe_megapixels=2., keyframe_count=4,
                             keyframe_times='', crop_left_percent=0., crop_top_percent=0.,
                             crop_right_percent=0., crop_bottom_percent=0.)
        g.add(11, 'H3A40Video', 'REFERENCE VIDEO | 5.2 TO 10 SECONDS', 0, 480,
              [('video', 'H3A40_VIDEO')], video_widgets, (470, 500))
        g.link(10, 0, 11, 'config', 'H3A40_CONFIG')
    for i in range(1, slots+1):
        x = 520 + ((i-1) % 2)*320
        y = ((i-1)//2)*280
        title = 'PHOTO 1 | PRIMARY FACE (required)' if i == 1 else 'PHOTO %d | ADDITIONAL REFERENCE' % i
        if i == 2 and profile['kind'] == 'photos':
            title = 'PHOTO 2 | ADDITIONAL REFERENCE (required*)'
        g.add(i, 'H3StudioOptionalImage', title, x, y,
              [('reference', 'H3_STILL_REFERENCE')],
              dict(image='(none)', enabled=True, upload='image'), (300, 250), collapsed=i>4)
    plan_x = 1220 if slots else 520
    g.add(12, 'H3A40Plan', 'PROMPT / REFERENCE MAPPING', plan_x, 0,
          [('plan','H3A40_PLAN'),('actual_references','IMAGE'),('reference_report','STRING')],
          dict(prompt=profile['prompt']), (540, 380))
    g.link(10,0,12,'config','H3A40_CONFIG')
    if video:
        g.link(11,0,12,'video','H3A40_VIDEO')
    for i in range(1, slots+1):
        g.link(i,0,12,'reference_%d'%i,'H3_STILL_REFERENCE')
    g.add(13,'PreviewImage','INPUT PREVIEW | CHECK IDENTITY AND CROP',plan_x,440,size=(540,440))
    g.link(12,1,13,'images','IMAGE')
    g.add(14,'H3A40Audit','REFERENCE REPORT | EFFECTIVE SIZES AND TAGS',plan_x,940,
          widgets=dict(report='',save_report=False),size=(540,260))
    g.link(12,2,14,'report','STRING')
    ex = plan_x+600
    g.add(19,'H3A40Encode','NATIVE REFERENCE ENCODING | CACHED',ex,0,
          [('conditioning','CONDITIONING'),('single_frame_latent','LATENT'),('vae','VAE'),('encoding_report','STRING')],size=(470,220))
    g.link(12,0,19,'plan','H3A40_PLAN')
    g.add(20,'H3A40Audit','ENCODING VRAM / ACTUAL VIDEO CANVAS',ex,280,
          widgets=dict(report='',save_report=False),size=(470,400))
    g.link(19,3,20,'report','STRING')
    rx=ex+530
    widgets=dict(encoding_report='',seed=18071042,control_after_generate='fixed')
    for i in (1,2):
        widgets.update({f'lora_{i}_enabled':False,f'lora_{i}_name':'(none)',
                        f'lora_{i}_strength':.6,f'lora_{i}_family':'H3 video / Eros'})
    g.add(15,'H3A40Render','GENERATE ONE STILL | OPTIONAL LORAS',rx,0,
          [('final_image','IMAGE'),('reference_left_result_right','IMAGE'),('run_report','STRING')],widgets,(480,430))
    g.link(12,0,15,'plan','H3A40_PLAN')
    for slot,name,kind in [(0,'conditioning','CONDITIONING'),(1,'latent','LATENT'),(2,'vae','VAE'),(3,'encoding_report','STRING')]:
        g.link(19,slot,15,name,kind)
    g.add(18,'H3A40Audit','RENDER VRAM / TIMING / SAVED REPORT',rx,490,
          widgets=dict(report='',save_report=True),size=(480,450))
    g.link(15,2,18,'report','STRING')
    sx=rx+540
    g.add(16,'SaveImage','FINAL PNG',sx,0,widgets=dict(filename_prefix='H3_A40_Identity/'+profile['prefix']),size=(540,570))
    g.link(15,0,16,'images','IMAGE')
    g.add(17,'PreviewImage','REFERENCE / RESULT COMPARISON',sx,630,size=(540,460))
    g.link(15,1,17,'images','IMAGE')
    instructions = ('H3 A40 IDENTITY MAX | 2026-12-30\n\n'
        'Starting settings are high-workload proposals, not A40 benchmarks. Output is adjustable from 0.25 to 4 MP. '
        'Start with the shipped settings; increase only after inspecting encoding and rendering peak VRAM. '
        'Keep the model/seed/prompt fixed for comparisons. One still, batch 1. INT8 HQ diffusion and 32B encoder, FP16 VAE.\n'
        'Standard H3: 50 steps, ER-SDE/simple. Eros: baked 8-step Turbo, Euler/simple, 12/3 shift. No extra Turbo.\n'
        'For video: 5.2 s at 1 MP reference cap starts near 124 frames. Up to 10 s is available. '
        'The native clip is trimmed to the H3 17*n+5 frame grid; long clips automatically fit a 90% margin of the existing 2 GiB decoded-pixel guard. '
        'See the report for actual frames and resolution. This is a CPU tensor guard, not a GPU memory guarantee. '
        'Auto = native video; Keyframes for all engines is an optional lower-cost fallback, not the same conditioning.\n'
        'For photos: slot 1 is the primary face. Photos-only requires slot 1 plus at least one additional active photo (*not necessarily slot 2). '
        'Hybrid requires slot 1 and video. Fill slots with useful views of the same person. Start with 2-4 photos for photos-only, 1-2 for hybrid. '
        'All connected active inputs are used; no silent dropping. Match reference sizing bounds each photo by output area.\n'
        'If OOM: first reduce output MP by 0.5, then reduce excess reference count or video MP/duration. '
        'No automatic retry, model substitution, or guarantee of exact likeness. Review generated details against the original media. '
        'Use models and reference media only with applicable authorization.')
    g.add(30,'Note','READ FIRST | HIGH-WORKLOAD TEST PROFILE',0,1260 if video else 1450,
          widgets={'text':instructions},size=(1120,480))
    g.data['extra']['h3_identity_max']={'profile':profile['kind'],'version':'2026-12-30','gpu_tested':False}
    gui=g.finish()
    api={k:v for k,v in g.api.items() if v['class_type']!='Note'}
    return gui,api
