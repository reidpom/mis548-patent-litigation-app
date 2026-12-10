"""MIS 548 demo app: which medical patents end up in court?

Offline version of the presentation dashboard. Reads only the frozen data files in ../dashboard/
(built by src/build_dashboard_data.py, src/build_dashboard_demo.py and src/build_dashboard_holdout.py). Nothing is retrained.

Run from project_data/:   streamlit run app/streamlit_app.py
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / 'dashboard'
ENS, BLUE, GRAY, INK, MUTED = '#d9663b', '#2f6fb0', '#b9b4ac', '#1a1a1a', '#6b6b6b'
KIND = {'Linear': GRAY, 'Deep': BLUE, 'Ensemble': ENS}
STEPS = ['1 · Find the lawsuits', '2 · What made it work', '3 · Deep vs. linear', '4 · One patent', '5 · New patents, 2013–14']
EXAMPLES = {'drug': [('Top-ranked', '8242131'), ('Also top-ranked', '8314086'), ('Ranked low', '8202908')],
            'device': [('Top-ranked', '8133229'), ('Also top-ranked', '8267206'), ('Ranked low', '8109954')]}
MODEL_COLS = [('Linear, metadata', 'p_lr', 'Linear'), ('Linear + text', 'p_lrtext', 'Linear'), ('Linear Cox', 'p_cox', 'Linear'),
              ('Graph network', 'p_gnn', 'Deep'), ('Claim attention', 'p_att', 'Deep'), ('DeepSurv', 'p_surv', 'Deep'),
              ('Fine-tuned', 'p_ft', 'Deep'), ('Ensemble', 'p_ens', 'Ensemble')]

st.set_page_config(page_title='Medical patent litigation risk', layout='wide', initial_sidebar_state='collapsed')
st.markdown("""<style>
.block-container {padding-top: 3rem; max-width: 1280px;}
h1 {font-family: Georgia, serif; font-weight: 400 !important; font-size: 2.1rem !important;}
.lead {font-family: Georgia, serif; font-size: 1.9rem !important; line-height: 1.25 !important; margin: .2rem 0 .6rem; max-width: 46ch;}
.lead b {font-weight: 400; background: rgba(217,102,59,.22); padding: 0 6px; border-radius: 4px;}
.muted {color: #6b6b6b; font-size: .95rem;}
[data-testid="stMetricValue"] {font-family: Georgia, serif; font-size: 2.4rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    rows = lambda n: pd.DataFrame(json.loads((DATA / f'{n}.json').read_text())['rows'])
    p = json.loads((DATA / 'patents.json').read_text())
    return {n: rows(n) for n in ['curve', 'models', 'steps', 'gains', 'barcode', 'claims']} | {
        'patents': pd.DataFrame(p['data'], columns=p['columns'])} | {
        f'h_{k}': pd.DataFrame(v['rows']) for k, v in json.loads((DATA / 'holdout.json').read_text()).items()}


D = load()


def base_layout(fig, h, **kw):
    fig.update_layout(**{'height': h, 'margin': dict(l=10, r=10, t=10, b=10), 'plot_bgcolor': 'white', 'paper_bgcolor': 'white',
                         'font': dict(size=15, color=INK), 'showlegend': False, **kw})
    fig.update_yaxes(tickfont=dict(size=15, color=INK))
    fig.update_xaxes(tickfont=dict(size=14, color=MUTED))
    return fig


def f3(v):
    return f'{v + 1e-9:.3f}'


# ---- header and navigation
st.session_state.setdefault('step', STEPS[0])
h1, h2 = st.columns([5, 1])
with h1:
    st.title('Which medical patents end up in court?')
with h2:
    group = st.segmented_control('Group', ['drug', 'device'], default='drug', format_func=str.title, key='group',
                                 label_visibility='collapsed') or 'drug'
cur = D['curve'][D['curve'].group == group]
first = cur.iloc[0]
st.markdown(f"<p class='muted'>Each patent is scored on the day it is granted. Test set: {first.test_patents:,} {group} patents "
            f"granted 2011–12, of which {first.sued_total:,} were sued within eight years.</p>", unsafe_allow_html=True)


def move(d):
    st.session_state.step = STEPS[max(0, min(len(STEPS) - 1, STEPS.index(st.session_state.step) + d))]


n1, n2, n3 = st.columns([8, 0.6, 0.9])
with n1:
    st.segmented_control('Step', STEPS, key='step', label_visibility='collapsed')
i = STEPS.index(st.session_state.step or STEPS[0])
n2.button('←', on_click=move, args=(-1,), disabled=i == 0, width='stretch')
n3.button('Next →', on_click=move, args=(1,), disabled=i == len(STEPS) - 1, width='stretch')
st.divider()

# ---- 1. find the lawsuits
if i == 0:
    st.session_state.setdefault('flag', 5.0)
    pc, sc = st.columns([1.7, 4], vertical_alignment='center')
    with pc:
        pre = st.pills('Presets', [1, 5, 10, 20], format_func=lambda v: f'{v}%', label_visibility='collapsed', key='pre')
        if pre and pre != st.session_state.get('_pre'):
            st.session_state.flag = float(pre)
        st.session_state._pre = pre
    with sc:
        flag = st.slider('Share of patents reviewed (%)', 0.5, 30.0, step=0.5, key='flag', label_visibility='collapsed')
    r = cur[cur.flag_pct == flag].iloc[0]
    st.markdown(f"<p class='lead'>Review the riskiest {flag:g}% and you catch <b>{r.caught_share:.0%}</b> of the patents later sued.</p>",
                unsafe_allow_html=True)

    bc = D['barcode'][D['barcode'].group == group]
    n, k = int(bc.n.iloc[0]), int(r.flagged)
    fig = go.Figure()
    rows_ = [('Deep ensemble', 'rank_ens', ENS, r.caught_share, 1), ('Linear model + claim text', 'rank_lrtext', BLUE, r.lrtext_share, 0)]
    for name, key, col, share, y in rows_:
        x = (bc[key] - 0.5) / n
        inside = bc[key] <= k
        for m, c, o in [(inside, col, 0.9), (~inside, MUTED, 0.45)]:
            fig.add_trace(go.Scatter(x=x[m], y=[y] * int(m.sum()), mode='markers', opacity=o,
                                     marker=dict(symbol='line-ns', size=42, line=dict(width=1.6, color=c)),
                                     customdata=bc.loc[m, ['patent_id', key]].values,
                                     hovertemplate='US %{customdata[0]}<br>rank %{customdata[1]:,} of ' + f'{n:,}<extra>{name}</extra>'))
        fig.add_annotation(x=0, y=y + 0.42, xref='x', yref='y', text=f'<b>{name}</b>  catches {share:.0%}', showarrow=False,
                           xanchor='left', font=dict(size=16))
        fig.add_shape(type='rect', x0=0, x1=k / n, y0=y - 0.3, y1=y + 0.3, fillcolor=col, opacity=0.16, line_width=0, layer='below')
        fig.add_shape(type='line', x0=k / n, x1=k / n, y0=y - 0.34, y1=y + 0.34, line=dict(color=INK, width=2, dash='dash'))
    fig.add_annotation(x=k / n, y=-0.55, text=f'review list: top {flag:g}%', showarrow=False, xanchor='left', xshift=6,
                       font=dict(size=13, color=MUTED))
    base_layout(fig, 330, hovermode='closest', margin=dict(l=30, r=30, t=10, b=10))
    fig.update_xaxes(range=[0, 1], tickvals=[0, .1, .25, .5, .75, 1], ticktext=['riskiest', 'top 10%', 'top 25%', 'top 50%', 'top 75%', 'safest'],
                     showgrid=False, zeroline=False)
    fig.update_yaxes(range=[-0.6, 1.65], visible=False)
    with st.container(border=True):
        st.markdown('**Every line is a patent that was later sued.** <span class="muted">Patents are lined up from riskiest (left) to '
                    'safest (right) by each model. The shaded strip is the review list.</span>', unsafe_allow_html=True)
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Sued patents caught by the ensemble', f'{r.caught} of {r.sued_total}')
    m2.metric('Patents to review', f'{r.flagged:,}')
    m3.metric('Of reviewed patents were sued', f'{r.precision:.0%}')
    m4.metric('The hit rate of random picking', f'{r.lift:.1f}×')
    st.caption(f'Random picking would catch about {flag:g}%. Scores rank patents; they are not probabilities, and they are probably '
               'somewhat optimistic because features and ensemble candidates were added after seeing test results. '
               'Step 5 checks them on 2013–14 grants that were scored once.')
    with st.expander('Show the full capture curve'):
        fig = go.Figure()
        for name, col, c, dash_ in [('Ensemble', 'caught_share', ENS, None), ('Linear + claim text', 'lrtext_share', BLUE, None),
                                    ('Linear, metadata', 'lr_share', MUTED, 'dash')]:
            fig.add_trace(go.Scatter(x=cur.flag_pct, y=cur[col], name=name, line=dict(color=c, width=3.5 if name == 'Ensemble' else 2, dash=dash_)))
        fig.add_trace(go.Scatter(x=cur.flag_pct, y=cur.flag_pct / 100, name='Random', line=dict(color='#999', dash='dot')))
        fig.add_vline(x=flag, line=dict(color='#999'))
        base_layout(fig, 340, showlegend=True, legend=dict(orientation='h', y=-0.2), hovermode='x unified')
        fig.update_xaxes(title='Share of patents reviewed (%)', ticksuffix='%', gridcolor='#eee')
        fig.update_yaxes(tickformat='.0%', range=[0, 1], gridcolor='#eee')
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

# ---- 2. what made it work
elif i == 1:
    s = D['steps'][D['steps'].group == group].reset_index(drop=True)
    g = s.dropna(subset=['gain'])
    big = g.loc[g.gain.idxmax()]
    st.markdown(f"<p class='lead'>The biggest jump came from <b>{big.step.lstrip('+ ').lower()}</b>, not from a deeper model.</p>",
                unsafe_allow_html=True)
    base = D['models'][D['models'].group == group].base_rate.iloc[0]
    colors = [ENS if j == len(s) - 1 else BLUE if row.step == big.step else GRAY for j, row in s.iterrows()]
    labels = [f'{f3(v)}' + ('' if pd.isna(gn) else f'  ({gn:+.3f})') for v, gn in zip(s.pr_auc, s.gain)]
    fig = go.Figure(go.Bar(y=[f'{a}<br><span style="font-size:12px;color:{MUTED}">{b}</span>' for a, b in zip(s.step, s.what)],
                           x=s.pr_auc, orientation='h', marker_color=colors, text=labels, textposition='outside',
                           hovertemplate='%{x:.3f}<extra></extra>'))
    base_layout(fig, 420)
    fig.update_yaxes(autorange='reversed', tickfont=dict(size=16))
    fig.update_traces(textfont=dict(size=17))
    fig.update_xaxes(range=[0, s.pr_auc.max() * 1.3], showgrid=False, visible=False)
    with st.container(border=True):
        st.markdown(f'**Ranking quality as information was added.** <span class="muted">PR-AUC, the average precision down the ranked '
                    f'list. Random scores {base - 1e-9:.3f}. The first four bars are logistic regression; the last is the deep ensemble.</span>',
                    unsafe_allow_html=True)
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    st.caption('Most of the prosecution-history jump comes from one feature: whether the patent went through accelerated examination, '
               'which was rare in the training years. Of the 242 accelerated test drug patents, 32% were sued, against 2% overall. '
               'The signal held on 2013–14 grants: 143 of 677 accelerated drug patents (21%) were sued within six years.' if group == 'drug' else
               'For devices every step is small and the intervals are wide, so the order of these bars is within noise.')

# ---- 3. deep vs linear
elif i == 2:
    st.markdown("<p class='lead'>" + ('Only the fine-tuned transformer and the ensemble clearly beat a linear model that also reads the claims.'
                if group == 'drug' else 'For devices, no deep model clearly beats a linear model that also reads the claims.') + '</p>',
                unsafe_allow_html=True)
    st.caption('These are 2011–12 test results. On the 2013–14 holdout the ensemble\'s lead over the linear model with claim text '
               'shrank to +0.010 and was no longer clear (step 5).' if group == 'drug' else
               'On the 2013–14 holdout the metadata-only linear model scored best (step 5).')
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown('**Gain over the linear model with claim text.** <span class="muted">95% intervals resample whole owners; faded ones '
                    'cross zero, so the gain is not clear.</span>', unsafe_allow_html=True)
        gn = D['gains'][D['gains'].group == group].sort_values('gain')
        fig = go.Figure()
        for _, row in gn.iterrows():
            c, o = (ENS if row.model == 'Ensemble' else BLUE), (1 if row.clear == 'yes' else 0.35)
            fig.add_trace(go.Scatter(x=[row.low, row.high], y=[row.model] * 2, mode='lines', line=dict(color=c, width=5), opacity=o, hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[row.gain], y=[row.model], mode='markers+text', marker=dict(color=c, size=16), opacity=o,
                                     text=[f'{row.gain:+.3f} ' + ('clear gain' if row.clear == 'yes' else 'not clear')], textposition='top center',
                                     hovertemplate=f'{row.model}: {row.gain:+.3f} ({row.low:+.3f} to {row.high:+.3f})<extra></extra>'))
        fig.add_vline(x=0, line=dict(color=INK, width=1.5))
        base_layout(fig, 380)
        fig.update_xaxes(tickformat='+.2f', gridcolor='#eee', zeroline=False)
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    with b, st.container(border=True):
        st.markdown('**PR-AUC of every model.** <span class="muted">Higher is better. Lines are 95% intervals; the dashed line is random.</span>',
                    unsafe_allow_html=True)
        md = D['models'][D['models'].group == group].sort_values('pr_auc')
        fig = go.Figure()
        for _, row in md.iterrows():
            c = KIND[row.kind]
            fig.add_trace(go.Scatter(x=[row.ci_low, row.ci_high], y=[row.model] * 2, mode='lines', line=dict(color=c, width=3), opacity=0.45, hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[row.pr_auc], y=[row.model], mode='markers+text', marker=dict(color=c, size=14), text=[f3(row.pr_auc)],
                                     textposition='middle right', hovertemplate=f'{row.model}: {f3(row.pr_auc)} ({f3(row.ci_low)} to {f3(row.ci_high)})<extra></extra>'))
        fig.add_vline(x=md.base_rate.iloc[0], line=dict(color=MUTED, dash='dash'))
        base_layout(fig, 380)
        fig.update_xaxes(range=[0, md.ci_high.max() * 1.12], gridcolor='#eee')
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
        st.caption('Gray = linear · blue = deep · orange = ensemble')

# ---- 4. one patent
elif i == 3:
    pats = D['patents'][D['patents'].group == group]
    ex = EXAMPLES[group]
    st.session_state.setdefault(f'pid_{group}', ex[0][1])
    cols = st.columns(len(ex) + 1)
    for c, (label, pid) in zip(cols, ex):
        if c.button(label, width='stretch', type='primary' if st.session_state[f'pid_{group}'] == pid else 'secondary'):
            st.session_state[f'pid_{group}'] = pid; st.session_state.revealed = False; st.rerun()
    with cols[-1].popover('Search all patents', width='stretch'):
        q = st.text_input('Title, owner or number', placeholder='insomnia, Abbott, 8242131')
        if q:
            words = q.lower().split()
            text = (pats.title + ' ' + pats.owner + ' ' + pats.patent_id).str.lower()
            hits = pats[text.apply(lambda s: all(w in s for w in words))].sort_values('rank').head(8)
            if hits.empty:
                st.write('No patents match. Try a shorter word or switch groups.')
            for _, h in hits.iterrows():
                if st.button(f'{h.title[:70]} · rank {h["rank"]:,}', key=f'hit{h.patent_id}'):
                    st.session_state[f'pid_{group}'] = h.patent_id; st.session_state.revealed = False; st.rerun()
    d = pats[pats.patent_id == st.session_state[f'pid_{group}']].iloc[0]
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown(f"<h3 style='font-family:Georgia,serif;font-weight:400;margin:0'>{html.escape(d.title)}</h3>"
                    f"<p class='muted'>{html.escape(d.owner)} · US {d.patent_id} · granted {d.granted}</p>", unsafe_allow_html=True)
        x1, x2 = st.columns(2)
        x1.metric(f'Risk rank of {len(pats):,}', f'{d["rank"]:,}')
        x2.metric('Already-sued patents it cites', f'{d.cites_sued:,}')
        st.session_state.setdefault('revealed', False)
        if st.button('Reveal what happened', type='primary'):
            st.session_state.revealed = not st.session_state.revealed
        if st.session_state.revealed:
            if d.sued:
                when = 'within weeks of grant' if d.years_to_suit < 0.1 else f'{d.years_to_suit} years after grant'
                st.error(f"Sued {when}, in {d.cases} {'case' if d.cases == 1 else 'cases'} within eight years.")
            else:
                st.success('No lawsuit within eight years of grant.')
    with b, st.container(border=True):
        st.markdown('**Where each model placed it.** <span class="muted">Percentile within its group: 100 is riskier than every other patent.</span>',
                    unsafe_allow_html=True)
        fig = go.Figure()
        for name, col, kind in reversed(MODEL_COLS):
            fig.add_trace(go.Scatter(x=[0, 100], y=[name] * 2, mode='lines', line=dict(color='#eee', width=2), hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[d[col]], y=[name], mode='markers+text', marker=dict(color=KIND[kind], size=15), text=[f'{d[col]:.1f}'],
                                     textposition='middle right', hovertemplate=f'{name}: riskier than {d[col]:.1f}% of patents<extra></extra>'))
        base_layout(fig, 320)
        fig.update_xaxes(range=[0, 112], showgrid=False, tickvals=[0, 50, 100])
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    with st.expander('What the claim-attention network read'):
        st.caption('Weight given to each independent claim, for sued patents and the 200 riskiest per group. The weights did not support our '
                   'idea that attention picks the shortest claim, so read them as a view inside the model, not an explanation.')
        cl = D['claims'][D['claims'].patent_id == d.patent_id].sort_values('weight', ascending=False).head(3)
        if cl.empty:
            st.write('Claim weights are not included for this patent.')
        for _, c in cl.iterrows():
            l, rr = st.columns([1, 8])
            l.markdown(f"**{c.weight:.0%}**<br><span class='muted'>{c.words} words</span>", unsafe_allow_html=True)
            rr.write(c.text)

# ---- 5. new patents, 2013-14 holdout
else:
    hm = D['h_models'][D['h_models'].group == group]
    hg = D['h_gains'][D['h_gains'].group == group]
    hb = D['h_budget'][D['h_budget'].group == group].reset_index(drop=True)
    new = hm[hm.period == '2013–14']
    ens = new[new.model == 'Ensemble'].iloc[0]
    rival = 'Linear + text' if group == 'drug' else 'Linear, metadata'
    lead = hg[(hg.period == '2013–14') & (hg.vs == rival)].iloc[0]
    if group == 'drug':
        st.markdown(f"<p class='lead'>On {ens.n:,} new drug patents the ranking held up: the riskiest 5% still caught "
                    f"<b>{ens.top5_recall:.0%}</b> of the lawsuits.</p>", unsafe_allow_html=True)
    else:
        best = new.loc[new.pr_auc.idxmax()]
        best_name = {'Linear, metadata': 'simple linear model on metadata', 'Linear + text': 'linear model with claim text'}.get(
            best.model, best.model.lower() + ' model')
        st.markdown(f"<p class='lead'>On {ens.n:,} new device patents the ensemble fell, and the <b>{best_name}</b> "
                    f"scored best.</p>", unsafe_allow_html=True)
    st.markdown("<p class='muted'>After the presentation we froze every recipe, retrained it with the same code and settings, and scored "
                "patents granted in 2013–14 once. Lawsuit data end in 2020, so both periods here count suits within six years of grant.</p>",
                unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('New patents scored once', f'{ens.n:,}')
    k2.metric('Sued within six years', f'{ens.positives:,}')
    k3.metric('Ensemble PR-AUC, 2013–14', f3(ens.pr_auc), f'{ens.pr_auc / ens.base_rate:.0f}× random', delta_color='off', delta_arrow='off')
    k4.metric(f'Ensemble vs {rival.lower()}', f'{lead.gain:+.3f}', 'not clear' if not lead.clear else 'clear', delta_color='off', delta_arrow='off')

    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown('**PR-AUC on the test years and on new patents.** <span class="muted">Hollow dot = 2011–12, filled dot = 2013–14. '
                    'Dashed line = random on 2013–14.</span>', unsafe_allow_html=True)
        order = new.sort_values('pr_auc').model.tolist()
        old = hm[hm.period == '2011–12'].set_index('model')
        fig = go.Figure()
        for name in order:
            r_new = new[new.model == name].iloc[0]
            c = KIND[r_new.kind]
            r_old = old.loc[name]
            fig.add_trace(go.Scatter(x=[r_old.pr_auc, r_new.pr_auc], y=[name] * 2, mode='lines', line=dict(color=c, width=3), opacity=0.45,
                                     hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[r_old.pr_auc], y=[name], mode='markers', marker=dict(color='white', size=13, line=dict(color=c, width=2.5)),
                                     hovertemplate=f'{name}, 2011–12: {f3(r_old.pr_auc)}<extra></extra>'))
            fig.add_trace(go.Scatter(x=[r_new.pr_auc], y=[name], mode='markers+text', marker=dict(color=c, size=14), text=[f3(r_new.pr_auc)],
                                     textposition='middle right' if r_new.pr_auc >= r_old.pr_auc else 'middle left',
                                     hovertemplate=f'{name}, 2013–14: {f3(r_new.pr_auc)} ({f3(r_new.ci_low)} to {f3(r_new.ci_high)})<extra></extra>'))
        fig.add_vline(x=ens.base_rate, line=dict(color=MUTED, dash='dash'))
        base_layout(fig, 380)
        hi = max(hm.pr_auc.max(), 0.01)
        fig.update_xaxes(range=[0, hi * 1.2], gridcolor='#eee')
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
        st.caption('Gray = linear · blue = deep · orange = ensemble. The 2011–12 values are from the retrained models.')
    with b, st.container(border=True):
        st.markdown('**Ensemble gain over each linear model.** <span class="muted">95% intervals resample whole owners; faded ones cross zero.</span>',
                    unsafe_allow_html=True)
        fig = go.Figure()
        for vs in ['Linear, metadata', 'Linear + text']:
            for per, sym in [('2011–12', 'circle-open'), ('2013–14', 'circle')]:
                row = hg[(hg.vs == vs) & (hg.period == per)].iloc[0]
                y = f'vs {vs.lower()}<br><span style="font-size:12px;color:{MUTED}">{per}</span>'
                o = 1 if row.clear else 0.35
                fig.add_trace(go.Scatter(x=[row.low, row.high], y=[y] * 2, mode='lines', line=dict(color=ENS, width=5), opacity=o, hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=[row.gain], y=[y], mode='markers+text', marker=dict(color=ENS, size=16, symbol=sym, line=dict(width=2.5, color=ENS)),
                                         opacity=o, text=[f'{row.gain:+.3f} ' + ('clear' if row.clear else 'not clear')], textposition='top center',
                                         hovertemplate=f'{per}: {row.gain:+.3f} ({row.low:+.3f} to {row.high:+.3f})<extra></extra>'))
        fig.add_vline(x=0, line=dict(color=INK, width=1.5))
        base_layout(fig, 380)
        fig.update_yaxes(autorange='reversed')
        lo_, hi_ = min(hg.low.min(), 0), max(hg.high.max(), 0)
        pad = (hi_ - lo_) * 0.25
        fig.update_xaxes(tickformat='+.2f', gridcolor='#eee', zeroline=False, range=[lo_ - pad, hi_ + pad])
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

    with st.container(border=True):
        st.markdown('**Sued patents caught at equal review budgets, 2013–14.** <span class="muted">Ensemble against the linear model with '
                    'claim text, reviewing the same number of patents.</span>', unsafe_allow_html=True)
        tbl = pd.DataFrame({'Review the top': hb.budget, 'Patents reviewed': hb.reviewed.map('{:,}'.format),
                            'Ensemble catches': [f'{e} of {s} ({e / s:.0%})' for e, s in zip(hb.ensemble_caught, hb.sued)],
                            'Linear + text catches': [f'{l} of {s} ({l / s:.0%})' for l, s in zip(hb.lr_text_caught, hb.sued)],
                            'Difference': hb.extra.map('{:+d}'.format),
                            'Recall gain, 95% interval (points)': [f'{g:+.1f} ({c})' for g, c in zip(hb.recall_gain_pts, hb.ci_owner)]})
        st.dataframe(tbl, hide_index=True, width='stretch')
    st.caption('Drug lawsuits can still be ranked at grant, but the deep models\' lead over a well-built linear model with text is no longer '
               'clear.' if group == 'drug' else
               'For devices the simple metadata model is the better choice; the ensemble\'s shortfall is not clear either.')

st.caption('Data: USPTO litigation dockets, PatentsView, USPTO PatEx, FDA Orange Book. Test patents granted 2011–12, holdout 2013–14; '
           'frozen predictions only. MIS 548 Deep Learning, University of Arizona.')
