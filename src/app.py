"""CourseAtlas — Focus UI (Gradio 6.x). Uses the original local RAG backend."""
from collections import Counter
from html import escape
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from .config import ALL_COURSES, COURSES, LLM_MODEL
from .vector_store import VectorStore, corpus_fingerprint
from .rag_chain import RAGChain
from .model_lifecycle import warm_models, unload_models


FOCUS = dict(bg='#ffffff', panel='#ffffff', subtle='#f4f5f5', line='#e2e5e4', text='#202927', muted='#64716e', accent='#24765f', tint='#e7f4ed', font=['Google Sans','Segoe UI','Arial','sans-serif'], name='Focus / minimal chat')

def theme_for(d):
    theme = gr.themes.Base(font=d['font'], radius_size=gr.themes.sizes.radius_md, spacing_size=gr.themes.sizes.spacing_md)
    values = dict(body_background_fill=d['bg'],body_text_color=d['text'],body_text_color_subdued=d['muted'],background_fill_primary=d['panel'],background_fill_secondary=d['subtle'],border_color_primary=d['line'],block_background_fill=d['panel'],block_border_color=d['line'],block_label_text_color=d['muted'],block_title_text_color=d['text'],input_background_fill=d['subtle'],input_border_color=d['line'],input_placeholder_color=d['muted'],input_border_color_focus=d['accent'],panel_background_fill=d['panel'],panel_border_color=d['line'],color_accent_soft=d['tint'],link_text_color=d['accent'],button_primary_background_fill=d['accent'],button_primary_background_fill_hover=d['accent'],button_primary_border_color=d['accent'],button_primary_text_color='#ffffff',button_secondary_background_fill=d['subtle'],button_secondary_border_color=d['line'],button_secondary_text_color=d['text'],button_secondary_background_fill_hover=d['tint'],accordion_text_color=d['text'],code_background_fill=d['subtle'],table_text_color=d['text'],table_border_color=d['line'],table_even_background_fill=d['panel'],table_odd_background_fill=d['subtle'])
    both={**values, **{k+'_dark':v for k,v in values.items()}}
    return theme.set(**both,body_text_size='14px',chatbot_text_size='14px',block_shadow='none',block_shadow_dark='none',prose_header_text_weight='650',button_primary_shadow='none',button_primary_shadow_dark='none')

def css_for(d):
    return f'''
    .gradio-container {{width:100%!important; max-width:1050px!important; padding:24px 30px!important; margin:auto!important; font-family:'Google Sans','Segoe UI',Arial,sans-serif!important;}}
    body, .gradio-container {{background:{d['bg']}!important; color:{d['text']}!important;}}
    footer {{display:none!important;}}
    #brandbar {{border-bottom:1px solid {d['line']}; padding:0 0 19px; margin-bottom:10px;}}
    .brandline {{display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;}}
    .brandleft {{display:flex; align-items:center; gap:12px;}}
    .brandmark {{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;background:{d['accent']};color:#fff;font-weight:750;font-size:22px;}}
    .brandname {{font-size:22px;font-weight:720;letter-spacing:-.7px;line-height:1.2;}}
    .branddesc,.meta {{color:{d['muted']};font-size:12px;}}
    .status {{display:inline-flex;align-items:center;gap:7px;font-size:12px;color:{d['muted']};border:1px solid {d['line']};padding:7px 11px;border-radius:20px;background:{d['panel']};}}
    .status i {{display:block;width:7px;height:7px;border-radius:50%;background:{d['accent']};}}
    .mainpanel {{background:{d['panel']}!important;border:1px solid {d['line']}!important;border-radius:14px!important;padding:18px!important;gap:14px!important;}}
    .eyebrow {{font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:{d['muted']};font-weight:700;margin-bottom:8px;}}
    .pane-description {{font-size:12px;color:{d['muted']};line-height:1.5;}}
    .course-row {{display:flex;justify-content:space-between;gap:7px;padding:10px 0;border-bottom:1px solid {d['line']};font-size:13px;}}
    .course-row:last-child {{border:0;}} .course-row span:last-child {{color:{d['muted']};font-size:11px;white-space:nowrap;}}
    .doc {{padding:8px 0;display:flex;gap:8px;align-items:flex-start;font-size:12px;line-height:1.35;}} .docicon {{color:{d['accent']};font-size:16px;}} .doc small {{color:{d['muted']};font-size:11px;}}
    .metrics {{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 7px;}}
    .metric {{border:1px solid {d['line']};background:{d['panel']};padding:9px 13px;border-radius:9px;min-width:95px;}} .metric b {{font-size:17px;display:block;}} .metric small {{font-size:11px;color:{d['muted']};}}
    #chat {{border:0!important;background:{d['panel']}!important;}}
    #chat .message {{line-height:1.55;}}
    #chat .message p:last-child > em:only-child {{font-size:0.85em!important;color:{d['muted']}!important;}}
    #toolbar {{align-items:center!important;gap:12px!important;}}
    #toolbar button {{white-space:nowrap!important;}}
    #toolbar > .form:has(#scope) {{overflow:visible!important;}}
    #scope {{box-sizing:border-box!important;min-width:0!important;width:100%!important;overflow:visible!important;}}
    #scope input {{box-sizing:border-box!important;min-width:0!important;max-width:100%!important;text-overflow:ellipsis!important;caret-color:transparent!important;}}
    #scope .wrap-inner, #scope input, #scope .icon-wrap {{cursor:pointer!important;}}
    #composer {{align-items:end!important;gap:8px!important;}} #composer button {{min-height:44px;}}
    .focusheading {{text-align:center;padding:14px 0 3px;}} .focusheading b {{font-size:25px;letter-spacing:-.6px;}}
    @media(max-width:740px) {{ .gradio-container {{padding:12px!important;}} .mainpanel {{padding:12px!important;}} #scope {{min-width:0!important;}} }}
    '''

def build_app(store=None, chain=None):
    store = store if store is not None else VectorStore.load(fingerprint=corpus_fingerprint())
    chain = chain if chain is not None else RAGChain(store)
    counts = Counter(c.metadata["course"] for c in store.chunks)
    files = sorted({(c.metadata["course"], c.metadata["source"]) for c in store.chunks})

    def ask(question, course, history):
        history = list(history or [])
        if not question or not question.strip():
            return history, ""
        try:
            result = chain.answer(question, course)
            answer = result.text
            if result.sources:
                sources = [f"[{s['id']}] {s['source']} ({s['location']}; {s['course']})"
                           for s in result.sources]
                answer += "\n\n*Sources: " + " · ".join(sources) + "*"
        except Exception:
            answer = "The local model or knowledge base is unavailable. Check Ollama and rebuild the index if needed."
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        return history, ""

    def picker():
        return gr.Dropdown([ALL_COURSES,*COURSES.values()],value=ALL_COURSES,label='Search scope',interactive=True,filterable=False,elem_id='scope',min_width=250)
    def course_list():
        gr.HTML('<div class="eyebrow">Knowledge base</div>'+''.join(f'<div class="course-row"><span>{escape(n)}</span><span>{counts[n]} chunks</span></div>' for n in COURSES.values()))
    def documents():
        gr.HTML('<div class="eyebrow">Documents</div>'+''.join(f'<div class="doc"><span class="docicon">▤</span><div>{escape(f)}<br><small>{escape(c)}</small></div></div>' for c,f in files))
    def chat_area(height):
        chat = gr.Chatbot(value=[],height=height,show_label=False,elem_id='chat',layout='bubble',feedback_options=None,buttons=['copy'],placeholder='Ask a question about your course materials.')
        with gr.Row(elem_id='composer'):
            question=gr.Textbox(placeholder='Ask a standalone course question…',show_label=False,lines=1,max_lines=4,scale=7,container=False,elem_id='question')
            submit=gr.Button('Ask',variant='primary',scale=1,min_width=75,elem_id='ask-button')
        return chat, question, submit
    with gr.Blocks(title="CourseAtlas | Course Q&A",analytics_enabled=False) as demo:
        gr.HTML(f'<div class="brandline"><div class="brandleft"><span class="brandmark">A</span><div><div class="brandname">CourseAtlas</div><div class="branddesc">Source-grounded course assistant</div></div></div><div class="status"><i></i>{escape(LLM_MODEL)}</div></div>',elem_id='brandbar')
        gr.HTML('<div class="focusheading"><b>Study with your course materials.</b><div class="pane-description">Ask a question, explore the answer, and check its sources.</div></div>')
        with gr.Row(elem_id='toolbar'):
            course=picker()
            with gr.Column(scale=2):
                gr.HTML(f'<div class="metrics"><div class="metric"><b>{len(COURSES)}</b><small>Courses</small></div><div class="metric"><b>{len(files)}</b><small>Documents</small></div><div class="metric"><b>{len(store.chunks)}</b><small>Chunks</small></div></div>')
            clear=gr.Button('New conversation',min_width=150)
        with gr.Column(elem_classes=['mainpanel']):
            chat,question,submit=chat_area(365)
        with gr.Accordion('Knowledge base & documents',open=False):
            with gr.Row():
                with gr.Column(): course_list()
                with gr.Column(): documents()
        submit.click(ask, [question, course, chat], [chat, question])
        question.submit(ask, [question, course, chat], [chat, question])
        clear.click(lambda: ([], ""), outputs=[chat, question])
    return demo


if __name__ == "__main__":
    try:
        app = build_app()
        warm_models()
        app.queue().launch(
            server_name="127.0.0.1",
            server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
            share=False, inbrowser=False,
            theme=theme_for(FOCUS), css=css_for(FOCUS), footer_links=[],
            head='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&amp;display=swap">',
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"{exc}\nRun python -m src.ingest before starting the app.") from exc
    finally:
        unload_models()
