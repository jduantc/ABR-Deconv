"""Generate waveform figures and a local HTML report from the comparison outputs."""
import csv
from html import escape
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

OUT = Path(__file__).resolve().parents[1]/'results/eeg_method_comparison'
sys.path.insert(0,str(OUT.parents[1]))
from eeg_comparison_data import example_trial

LAGS = (np.arange(256)-50)/10
METHODS = {'dps':('DiffWave DPS','#106f75'), 'wiener':('Wiener','#b85b30'),
           'ls':('Least squares','#637592'), 'ridge':('Ridge','#637592'), 'unguided':('Unguided DiffWave','#825998'),
           'prior_mean':('Prior mean','#a29b90'), 'zero':('Zero','#858585')}
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False, 'axes.spines.right':False,
                     'axes.labelcolor':'#263345','text.color':'#213046','axes.titleweight':'bold',
                     'font.size':10,'axes.edgecolor':'#aebac7','figure.facecolor':'white'})


def save(fig, name):
    for extension in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{extension}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def tidy(ax):
    ax.grid(axis='y',color='#dbe4ed',alpha=.75,linewidth=.7)
    ax.set_axisbelow(True)


def waveform(ax,data,group,case,title,show=('dps','wiener','ls'),extra=None):
    key = f'{group}__{case}__'
    if key+'target' not in data:
        ax.set_axis_off()
        return
    target = ('Independent reference' if group.startswith('real') else 'Isolated-pip ABR'
              if group.startswith('phys') else 'Ground truth')
    ax.plot(LAGS,data[key+'target'],color='#232833',lw=2.2,label=target)
    if extra=='draws':
        for wave in data[key+'dps_draws']:
            ax.plot(LAGS,wave,color=METHODS['dps'][1],lw=.95,alpha=.27)
    if extra=='effective':
        ax.plot(LAGS,data[key+'effective'],color='#876697',lw=1.5,ls=':',label='Effective kernel')
    for method in show:
        name,color = METHODS[method]
        ax.plot(LAGS,data[key+method],color=color,lw=1.65 if method!='ls' else 1.05,
                alpha=.95,ls='--' if method=='ls' else '-',label=name)
    ax.axvline(0,color='#9daabb',lw=.8,ls=':')
    ax.set(title=title,xlabel='Time from pulse (ms)',ylabel='ABR (µV)',xlim=(-5,20.5))
    tidy(ax)


def wave_grid(data, cases, title, filename, show=('dps','wiener')):
    fig,axes = plt.subplots(1,len(cases),figsize=(4.5*len(cases),3.7),sharey=True,layout='constrained')
    for ax,(group,case,label) in zip(np.atleast_1d(axes),cases):
        waveform(ax,data,group,case,label,show=show)
    ax = next((a for a in np.atleast_1d(axes) if a.get_lines()), None)
    if ax:
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(title,fontsize=17,fontweight='bold')
    save(fig,filename)


def condition_label(group):
    if group.startswith('white_'):
        _,noise,seconds=group.split('_')
        return f'White noise · {noise} µV SD · {seconds} s'
    labels = {
        'calibrated_white':'White noise at measured EEG RMS',
        'recorded_white_model':'Recorded background, white measurement model',
        'recorded_colored_model':'Recorded background, colored measurement model',
        'real_single':'Recorded EEG, target only',
        'real_joint':'Recorded EEG, joint fit',
        'real_joint_colored':'Recorded EEG, colored joint fit',
        'real_shuffle':'Recorded EEG, shifted-pulse control',
        'phys_noiseless':'Carney–Verhulst, noiseless',
        'phys_white':'Carney–Verhulst with white noise',
        'phys_background':'Carney–Verhulst with recorded background',
    }
    if group.startswith('phys_'):
        return labels[group]
    kind,seconds=group.rsplit('_',1)
    return f'{labels[kind]} · {seconds} s target'


def mean(rows,group,method,field):
    v=[float(r[field]) for r in rows if r['group']==group and r['method']==method and r[field]!='']
    return np.mean(v) if v else float('nan')


def main():
    data = dict(np.load(OUT/'predictions.npz'))
    with (OUT/'metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    if (OUT/'ridge_metrics.csv').exists():
        data.update(dict(np.load(OUT/'ridge_waveforms.npz')))
        with (OUT/'ridge_metrics.csv').open() as f:
            present = {r['group'] for r in rows}
            rows.extend(r for r in csv.DictReader(f) if r['group'] in present)
    groups = list(dict.fromkeys(r['group'] for r in rows))
    selection=json.loads((OUT/'selection.json').read_text())
    for group,penalty in json.loads((OUT/'ridge_selection.json').read_text()).items():
        if group in selection:
            selection[group]['ridge'] = penalty
    wave_grid(data,[(f'white_{noise}_0.5','case04',f'{noise} µV noise SD') for noise in ('0.05','0.2','0.5')],
              'ABR reconstruction with white noise','01_white_noise_reconstructions')
    fig,axes = plt.subplots(2,3,figsize=(13.2,6.3),sharey=True,layout='constrained')
    background_conditions = [
        ('calibrated_white','White noise at measured RMS'),
        ('recorded_white_model','Recorded background'),
        ('recorded_colored_model','Recorded background with PSD weights')]
    for row,seconds in enumerate(('0.5','5')):
        for col,(key,label) in enumerate(background_conditions):
            waveform(axes[row,col],data,f'{key}_{seconds}','case04',f'{seconds} s · {label}',
                     show=('dps','wiener'))
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('ABR reconstruction at equal background RMS',fontsize=17,fontweight='bold')
    save(fig,'02_recorded_noise_reconstructions')
    fig,axes = plt.subplots(2,3,figsize=(13.2,6.6),layout='constrained')
    any_phys=False
    for col,(group,label) in enumerate(zip(('noiseless','white','background'),('Model signal only','Added white noise','Recorded background'))):
        k='phys_'+group
        if k not in groups:
            continue
        any_phys=True
        waveform(axes[0,col],data,k,'case04',label,show=('dps','wiener'),extra='effective')
        prefix=k+'__case04__'
        pulse=data[prefix+'p']
        clean=data[prefix+'clean']
        t=np.arange(len(clean))/10
        axes[1,col].plot(t,clean,color='#232833',lw=1.15,label='Physiological model')
        for wave, color, name in [('target','#637592','Isolated-pip convolution'),('effective','#876697','Effective kernel convolution')]:
            axes[1,col].plot(t,fftconvolve(pulse,data[prefix+wave])[50:50+len(t)],
                            color=color,lw=1,alpha=.8,label=name)
        axes[1,col].set(xlim=(50,120),xlabel='Recording time (ms)',ylabel='Evoked signal (µV)')
        tidy(axes[1,col])
    if any_phys:
        axes[0,0].legend(frameon=False,fontsize=8)
        axes[1,0].legend(frameon=False,fontsize=8)
        fig.suptitle('Carney–Verhulst responses and convolution estimates',fontsize=17,fontweight='bold')
        save(fig,'03_physiology_reconstructions')
    else:
        plt.close(fig)

    test=('sub-exp301','sub-exp304')
    real='real_joint_colored_300'
    if real in groups:
        fig,axes=plt.subplots(2,2,figsize=(10.9,6.5),sharey='row',layout='constrained')
        for col,subject in enumerate(test):
            waveform(axes[0,col],data,real,subject,subject,show=('dps','wiener','ridge'))
            waveform(axes[1,col],data,real,subject,'Eight DPS draws',show=('dps',),extra='draws')
        axes[0,0].legend(frameon=False,fontsize=8)
        axes[1,0].legend(frameon=False,fontsize=8)
        fig.suptitle('ABRs reconstructed from 5 minutes of recorded EEG',fontsize=17,fontweight='bold')
        save(fig,'04_real_eeg_reconstructions')

    if real in groups:
        fig,axes=plt.subplots(1,2,figsize=(10.8,3.7),sharey=True,layout='constrained')
        sos=butter(2,[80,1500],btype='bandpass',fs=10000,output='sos')
        for ax,subject in zip(axes,test):
            prefix=f'{real}__{subject}__'
            a,b=data[prefix+'halves']
            for h,name,color in [(a,'Reference half 1','#6b7b96'),(b,'Reference half 2','#b96c45'),
                                 (data[prefix+'target'],'Full reference','#232833')]:
                trace=sosfiltfilt(sos,np.pad(h,100))[100:-100]
                ax.plot(LAGS,trace,color=color,lw=1.5,label=name)
            ax.set(title=subject,xlabel='Time from pulse (ms)',ylabel='ABR (µV)')
            tidy(ax)
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle('Independent ABR reference halves · 80–1500 Hz display',fontsize=16,fontweight='bold')
        save(fig,'07_reference_repeatability')

    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    for ax,keys,times,title in [
        (axes[0],[f'white_0.2_{i}' for i in ('0.5','5','30')],[.5,5,30],'Synthetic EEG · 0.2 µV white noise'),
        (axes[1],[f'real_joint_colored_{i}' for i in (30,120,300,600)],[35.2,123.2,308,607.2],'Recorded EEG · independent reference')]:
        if not any(k in groups for k in keys):
            ax.set_axis_off()
            continue
        for method in METHODS:
            name,color=METHODS[method]
            if method=='ridge' and 'Recorded' not in title or method=='ls' and 'Recorded' in title:
                continue
            ax.plot(times,[mean(rows,k,method,'abr_rmse_uv') for k in keys],marker='o',ms=4,color=color,
                    label=name,lw=1.7 if method in ('dps','wiener') else 1.1)
            if 'Recorded' in title and method in ('dps','wiener','ridge'):
                for t,k in zip(times,keys):
                    values = [float(r['abr_rmse_uv']) for r in rows if r['group']==k and r['method']==method]
                    if values:
                        ax.vlines(t,min(values),max(values),color=color,alpha=.27,lw=2)
        ax.set(xscale='log',yscale='log',title=title,xlabel='Usable EEG (seconds)',ylabel='ABR RMSE (µV)')
        ax.set_xticks(times,[f'{t:g}' for t in times])
        tidy(ax)
    for ax in axes:
        ax.legend(frameon=False,fontsize=8)
    save(fig,'05_error_vs_recording_duration')

    if real in groups:
        fig,axes=plt.subplots(2,2,figsize=(10.8,5.2),sharex=True,sharey='row',layout='constrained')
        for col,subject in enumerate(test):
            with np.load(OUT/f'{subject}.npz') as recording:
                token=int(recording['tokens'][69])
            pulses,eeg=example_trial(subject,token)
            time=np.arange(len(eeg))/10
            axes[0,col].plot(time,eeg,color='#232833',lw=1.1)
            axes[0,col].set(title=f'{subject} · held-out token {token}',ylabel='Recorded EEG (µV)')
            for method in ('dps','wiener','ridge'):
                name,color=METHODS[method]
                prediction=fftconvolve(pulses,data[f'{real}__{subject}__{method}'])[50:50+len(eeg)]
                axes[1,col].plot(time,prediction,label=name,color=color,lw=1.3)
            axes[1,col].set(xlim=(100,350),xlabel='Trial segment (ms)',ylabel='Predicted target band (µV)')
            for ax in axes[:,col]:
                tidy(ax)
        axes[1,0].legend(frameon=False,fontsize=8)
        fig.suptitle('Measured EEG and predicted 4 kHz left-ear contribution',fontsize=16,fontweight='bold')
        save(fig,'08_real_eeg_target_prediction')

    if 'real_shuffle_300' in groups:
        fig,axes=plt.subplots(1,2,figsize=(10.8,4.0),sharey=True,layout='constrained')
        for ax,subject in zip(axes,test):
            labels=['dps','wiener','ridge','unguided','prior_mean']
            y=np.arange(len(labels))
            for offset,group,label,color in [(-.16,real,'Correct timing','#106f75'),(.16,'real_shuffle_300','Shifted timing','#a6aebf')]:
                values=[next(float(r['held_gain_nv2']) for r in rows if r['case']==subject and r['group']==group and r['method']==method) for method in labels]
                ax.barh(y+offset,values,height=.29,color=color,label=label)
            ax.axvline(0,color='#46586c',lw=.8)
            ax.set(yticks=y,yticklabels=[METHODS[m][0] for m in labels],title=subject,
                   xlabel='Held-out EEG prediction gain (nV²)')
            ax.set_ylim(len(labels)-.5,-.5)
            tidy(ax)
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle('Held-out prediction with correct and shifted pulse times',fontsize=16,fontweight='bold')
        save(fig,'06_held_out_eeg_prediction')

    records=[]
    for group in groups:
        for method in {r['method']:None for r in rows if r['group']==group}:
            records.append(dict(group=group,method=method,
                mean_abr_rmse_uv=mean(rows,group,method,'abr_rmse_uv'),
                mean_held_gain_nv2=mean(rows,group,method,'held_gain_nv2'),
                mean_effective_rmse_uv=mean(rows,group,method,'effective_rmse_uv')))
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    shape = []
    peak_window = (LAGS>=2)&(LAGS<=9)
    for group in groups:
        if not group.startswith('real_'):
            continue
        for subject in test:
            prefix = f'{group}__{subject}__'
            for method in ('target','dps','wiener','ls','unguided'):
                h = data[prefix+method]
                peak = np.flatnonzero(peak_window)[np.argmax(h[peak_window])]
                trough = h[min(peak+5,255):min(peak+61,256)].min()
                shape.append(dict(group=group,subject=subject,method=method,
                                  positive_peak_ms=LAGS[peak],peak_to_trough_uv=h[peak]-trough))
    if shape:
        with (OUT/'morphology.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(shape[0]))
            writer.writeheader()
            writer.writerows(shape)
    write_report(rows,groups,selection)


def write_report(rows,groups,selection):
    def n(value, digits=5):
        return f'{value:.{digits}f}' if np.isfinite(value) else '—'

    figures = [
        ('01_white_noise_reconstructions','White noise'),
        ('02_recorded_noise_reconstructions','EEG background'),
        ('03_physiology_reconstructions','Carney–Verhulst physiology'),
        ('04_real_eeg_reconstructions','Recorded EEG'),
        ('05_error_vs_recording_duration','Recording duration'),
        ('06_held_out_eeg_prediction','Held-out EEG prediction'),
        ('07_reference_repeatability','Reference repeatability'),
        ('08_real_eeg_target_prediction','Measured EEG and predicted target-band contribution')]
    plot_html=''.join(f'<figure><img src="{name}.png" alt="{title}"><figcaption>{title} · <a href="{name}.pdf">PDF</a></figcaption></figure>'
                      for name,title in figures if (OUT/f'{name}.png').exists())
    real_groups=[g for g in groups if g.startswith('real_joint_colored')]
    tables=[]
    for group in groups:
        choice=selection[group if group!='real_shuffle_300' else 'real_joint_colored_300']
        for method,(label,_) in METHODS.items():
            if not any(r['method']==method and r['group']==group for r in rows):
                continue
            tables.append(f'<tr><td>{escape(condition_label(group))}</td><td>{label}</td>'
                          f'<td>{n(mean(rows,group,method,"abr_rmse_uv"))}</td>'
                          f'<td>{n(mean(rows,group,method,"effective_rmse_uv"))}</td>'
                          f'<td>{n(mean(rows,group,method,"held_gain_nv2"),1)}</td>'
                          f'<td>{n(choice.get({"dps":"guidance","wiener":"wiener","ridge":"ridge"}.get(method,""),float("nan")),4)}</td></tr>')
    best=[]
    for group in real_groups:
        primary=min(METHODS,key=lambda m:mean(rows,group,m,'abr_rmse_uv'))
        predict=max(METHODS,key=lambda m:mean(rows,group,m,'held_gain_nv2'))
        best.append(f'<li>At the {group.rsplit("_",1)[1]} second target, {METHODS[primary][0]} had the lowest reference RMSE '
                    f'({n(mean(rows,group,primary,"abr_rmse_uv"))} µV). {METHODS[predict][0]} had the highest '
                    f'held-out EEG prediction gain ({n(mean(rows,group,predict,"held_gain_nv2"),1)} nV²).</li>')
    controlled = ''
    if 'white_0.2_0.5' in groups:
        ds=n(mean(rows,'white_0.2_0.5','dps','abr_rmse_uv'))
        ws=n(mean(rows,'white_0.2_0.5','wiener','abr_rmse_uv'))
        controlled += f'<li>At 0.2 µV white noise and 0.5 seconds, mean ABR RMSE was {ds} µV for DPS and {ws} µV for Wiener.</li>'
    if 'recorded_white_model_0.5' in groups:
        ds=n(mean(rows,'recorded_white_model_0.5','dps','abr_rmse_uv'))
        gs=selection['recorded_white_model_0.5']['guidance']
        controlled += f'<li>With 0.5 seconds of recorded background, DPS selected guidance {gs:g} and reached {ds} µV ABR RMSE. The table shows the comparison with white noise at the same RMS.</li>'
    if 'recorded_colored_model_5' in groups:
        ds=n(mean(rows,'recorded_colored_model_5','dps','abr_rmse_uv'))
        ds_raw=n(mean(rows,'recorded_white_model_5','dps','abr_rmse_uv'))
        ws=n(mean(rows,'recorded_colored_model_5','wiener','abr_rmse_uv'))
        ws_raw=n(mean(rows,'recorded_white_model_5','wiener','abr_rmse_uv'))
        controlled += f'<li>With five seconds of recorded background, PSD weights changed the mean DPS error from {ds_raw} to {ds} µV and the mean Wiener error from {ws_raw} to {ws} µV.</li>'
    timing = ''
    if 'real_shuffle_300' in groups:
        correct = n(mean(rows,'real_joint_colored_300','dps','held_gain_nv2'),1)
        shifted = n(mean(rows,'real_shuffle_300','dps','held_gain_nv2'),1)
        timing = f'<p>The five-minute DPS estimate was closer to the independent reference in the colored joint comparison. Its held-out prediction gain was {correct} nV² with correct timing and {shifted} nV² after shifting the fitting pulses. This comparison provides no evidence that the five-minute waveform recovered the target response from the EEG. The Wiener noise multiplier was 10,000 in this condition and the result was close to the prior mean.</p>'
    failed = [r for r in rows if r.get('dps_status')=='unguided fallback']
    fallback = ''
    if failed:
        names = ', '.join(f'{r["group"]} ({r["case"]})' for r in failed)
        fallback = f'<p>The validation-selected DPS guidance caused non-finite samples in {len(failed)} test cases. The plotted means and scores use the unguided fallback for those cases. The affected cases were {escape(names)}.</p>'
    repeat=''
    repeat_path=OUT/'repeatability.csv'
    if repeat_path.exists():
        with repeat_path.open() as f:
            paired=list(csv.DictReader(f))
        items=''.join(f'<tr><td>{r["subject"]}</td><td>{METHODS[r["method"]][0]}</td>'
                      f'<td>{float(r["between_reconstructions_rmse_uv"]):.5f}</td></tr>' for r in paired)
        repeat=f'<h2>Independent reconstructions</h2><p>Each method was fit to two disjoint sets of about five minutes each. Lower disagreement indicates greater repeatability. The waveform and held-out prediction results show whether the fit benefited from using the measurements.</p><table><thead><tr><th>Participant</th><th>Method</th><th>Between-fit RMSE (µV)</th></tr></thead><tbody>{items}</tbody></table><p><a href="repeatability.csv">Per-participant repeatability scores</a></p>'
    (OUT/'REPORT.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>EEG-to-ABR reconstruction comparison</title><style>
body{{font:16px/1.6 system-ui;color:#213046;max-width:1120px;padding:32px;margin:auto}}
h1{{line-height:1.13;font-size:40px}} h2{{margin-top:42px}} figure{{margin:30px 0}}
img{{width:100%;height:auto}} figcaption{{color:#58697b}} td,th{{padding:7px 12px;border-bottom:1px solid #e6eaef;text-align:left}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums}} a{{color:#106f75}}
</style><main><h1>Reconstructing ABRs from EEG</h1>
<p>DiffWave DPS, Wiener deconvolution and least squares use the same pulse timings and measurement windows. Results cover simulated recordings with known targets, Carney–Verhulst model responses, and real peaky-speech EEG.</p>
<h2>Recorded EEG results</h2><ul>{''.join(best)}</ul>
<p>These are results from two previously explored participants. The independent reference uses separate stimulus trials and retains measurement noise. The two reference halves differ by about 0.060 µV RMSE in each test participant before the extra display filter. Their discrepancies are 0.01178 and 0.01715 µV after the 80–1500 Hz display filter. The primary RMSE uses the original references. Positive held-out prediction gain means the ABR improves prediction compared with the fitted nuisance-only baseline. Zero gain is the baseline. Gain is the change in mean squared prediction error measured in nV².</p>
{timing}{fallback}<h2>Controlled simulations</h2><ul>{controlled}</ul>{plot_html}{repeat}<h2>Protocol</h2>
<p>DiffWave-M uses the 300,000-update seed-0 EMA checkpoint, the cosine schedule with 200 reverse steps, four draws during validation and eight during testing. The Wiener estimate uses the mean and covariance of 4,000 generated training-prior waveforms and the specified measurement covariance. Least squares uses a relative singular-value cutoff of 10⁻⁸. The real EEG comparison also includes a ridge baseline with the penalty chosen on validation. The score table includes the large errors from least squares with the PSD weights. Vertical ranges in the recorded EEG duration plot span the two test participants for DPS, Wiener, and ridge. The main waveform and timing-control figures focus on the regularized estimates. The displayed DPS line averages its eight draws.</p>
<p>The synthetic comparison uses 4 validation and 8 test ABRs per condition. In the background comparison, each recorded segment is paired with RMS-matched white noise. The colored measurement model uses an inverse PSD estimated before playback with a floor and an 80–1500 Hz passband. The colored comparison uses those same weights for the measurement-based methods. Frequency bins outside the passband have zero weight, leaving directions that the data constrain weakly.</p>
<p>The physiological cases compare different stimulus sequences, with the same background clip reused within each participant in the recorded-noise condition. The Carney–Verhulst simulation drives the Zilany, Bruce and Carney auditory nerve with 4 kHz pips, then applies the Verhulst cochlear nucleus and inferior colliculus stages. The isolated response supplies the reference. Its peak was scaled to 0.10 µV, with the same gain used for all repeated-pulse model traces. The effective convolution kernel uses four separate noiseless model runs. Absolute amplitudes depend on this chosen gain. On eight new pulse sequences, clean EEG prediction RMSE averaged 0.00982 µV for convolution with the isolated ABR and 0.00354 µV for convolution with the effective kernel. The effective kernel differed from the isolated ABR by 0.00816 µV RMSE.</p>
<p>For recorded EEG, sub-exp302 supplies validation. Sub-exp301 and sub-exp304 supply test results. For each participant, up to 69 distinct wizard-story trials are used for estimation, 30 other trials for prediction scoring, and 100 additional trials for the reference. A trial contributes 8.8 usable seconds. The joint fit includes the nine other band/ear pulse trains, with four waveform basis functions for each. The 5 minute control circularly shifts the 4 kHz left-ear pulse train within each fitting trial and uses the actual pulse train to score separate trials. The table includes the single-band, joint and colored joint comparisons. Tuning uses known-target RMSE in simulation and held-out prediction error on the validation recording for real EEG. DPS guidance includes zero and extends to 3000 when the initial sweep selects the upper endpoint. The Wiener noise multiplier spans 0.01 to 100 initially and is extended when validation selects an endpoint.</p>
<p><a href="metrics.csv">Per-case measurements</a> · <a href="summary.csv">Aggregate measurements</a> · <a href="protocol.json">Trial splits and checkpoint</a> · <a href="selection.json">Validation sweeps</a> · <a href="ridge_metrics.csv">Ridge baseline</a> · <a href="morphology.csv">Peak measurements</a></p>
<p>Reproduce the comparison with the scripts in <code>experiments/</code>. Generate the physiological traces with <code>carney_verhulst_pair.py</code>, then run <code>compare_eeg_methods.py</code>, <code>eeg_ridge_baseline.py</code>, <code>eeg_reconstruction_repeatability.py</code>, and <code>report_eeg_methods.py</code>.</p><h2>Mean test scores</h2><table><thead><tr><th>Condition</th><th>Method</th><th>ABR RMSE (µV)</th><th>Effective-kernel RMSE (µV)</th><th>EEG gain (nV²)</th><th>Selected parameter</th></tr></thead><tbody>{''.join(tables)}</tbody></table>
</main></html>''')
    

if __name__=='__main__':
    main()
