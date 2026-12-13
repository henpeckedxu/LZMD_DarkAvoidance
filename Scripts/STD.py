#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
from scipy.stats import fisher_exact
import numpy as np
import pingouin as pg
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
import os
import scipy.stats as stats


# In[ ]:


dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Crispr/data/Behavior_test/SauronRaw/20241016_StandardBattery-selected/'

df_battery = pd.read_csv(dir+'StandardBattery.csv')


# In[ ]:


df_battery['timepoint']=(df_battery['ms']//10)
df_stimulus = df_battery.drop_duplicates(['timepoint']).set_index('timepoint')
df_stimulus = df_stimulus.loc[:,~(df_stimulus.columns=='none')]
df_stimulus.transpose()


# In[ ]:


f, ax = plt.subplots(df_stimulus.shape[1]-1,1, figsize=(45,20), sharex=True)
distance_list = []
df_distance_dic = {}
for i in range (1, df_stimulus.shape[1]):
    sti = df_stimulus.columns[i]
    df_temp = df_stimulus.iloc[:, i:i+1].transpose()
    sti_start = df_temp.transpose()[df_temp.transpose()>0].dropna().index[0]
    sti_end = df_temp.transpose()[df_temp.transpose()>0].dropna().index[-1]
    sns.heatmap(df_temp, ax=ax[i-1], vmin=0, cbar=False)
    ax[i-1].set_xticklabels('')
    ax[i-1].set_yticklabels('')
    ax[i-1].set_ylabel(sti, fontsize=20)
    ax[i-1].set_xlabel('')
plt.show()


# In[ ]:


df_std_sv = pd.read_csv(dir+'STD_activity.csv')
df_std_sv = df_std_sv.iloc[:, 41:]
df_std_sv.columns = df_std_sv.columns.astype(int)


# In[ ]:


custom_params = {"axes.spines.right": True, "axes.spines.top": True,
                 "xtick.labelsize":15,"ytick.labelsize":15,}
sns.set_theme(style="whitegrid", rc=custom_params)

f, ax = plt.subplots(1,1, figsize=(12,5),sharey=True)
g=sns.lineplot(df_std_sv.iloc[:48, :120000].mean(), color='#db4646')
g=sns.lineplot(df_std_sv.iloc[48:, :120000].mean(), color='#37B0ED')
g=sns.lineplot(pd.concat([df_std_sv.iloc[48:, :120000].mean(),df_std_sv.iloc[:48, :120000].mean()],axis=1).min(axis=1),color='grey')
g.set_xlim(-1000,121000)
g.set_xticks(np.arange(0, 121000, 6000))
g.set_xticklabels('')

g.set_ylim(-20,420)
g.set_yticks(np.arange(0, 420, 100))
plt.show()


# In[ ]:


##plot the trace by downsampling the frames
##every 100 frames were consolidated into one frame using the mean MI
f, ax = plt.subplots(1,1, figsize=(12,5),sharey=True)
df_plot1 = df_std_sv.iloc[:48, :120000].mean().reset_index()
df_plot1['1hz'] = df_plot1['index']//100
df_plot1 = df_plot1.groupby('1hz').mean()[0]
g = sns.lineplot(df_plot1, color='#db4646')

df_plot2 = df_std_sv.iloc[48:, :120000].mean().reset_index()
df_plot2['1hz'] = df_plot2['index']//100
df_plot2 = df_plot2.groupby('1hz').mean()[0]
g = sns.lineplot(df_plot2, color='#37B0ED')

g = sns.lineplot(pd.concat([df_plot1, df_plot2],axis=1).min(axis=1), color='grey')

g.set_xlim(-10,1210)
g.set_xticks(np.arange(0, 1210, 60))
g.set_xticklabels('')
g.set_xlabel('')

g.set_ylim(-2,122)
g.set_yticks(np.arange(0, 122, 20))
g.set_ylabel('')

plt.show()


# In[ ]:


#define a function for box plot
def boxplot_accum_dpixel(df_plot):
    import math
    #df_plot = df_plot.melt(id_vars='treatment',value_name='mi')
    #df_plot.rename(columns={'variable':'param'}, inplace=True)
    custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                     "xtick.labelsize":8,"ytick.labelsize":8}
    sns.set_style("white",rc=custom_params)
    f, ax = plt.subplots(1,1, figsize=(4,2))
    g = sns.boxplot(
        data=df_plot, 
        x='param', 
        y='mi', 
        hue='treatment',
        ax=ax,
        palette=['#db4646','#37B0ED'],
        fill = True,
        showfliers=False
    )
    
    g = sns.stripplot(
        data=df_plot, 
        x='param', 
        y='mi', 
        hue='treatment',
        palette=['#db4646','#37B0ED'],
        size=4,
        ax=ax,
        dodge=True
    )
    
    magnitude= 10**round(math.log(df_plot['mi'].max(),10))
    ymax= magnitude*(df_plot['mi'].max()//magnitude+1)
    if ymax//magnitude<3:
        stepsize = magnitude/2
    else:
        stepsize = magnitude
    g.set_xlabel('')
    g.set_ylabel('')
    g.set_ylim((stepsize/10)*(-1), ymax*1.01)
    g.set_yticks(np.arange(0,ymax*1.01,stepsize))
    
    if magnitude>=1e4:
        g.set_yticklabels((np.arange(0,ymax*1.01,stepsize)/1e3).astype(int), fontsize=15)
    else:
        g.set_yticklabels(np.arange(0,ymax*1.01,stepsize).astype(int), fontsize=15)
    g.set_xticklabels('')
    g.set_yticklabels('')
    plt.legend().remove()
    plt.show()
    plt.close(f)


# In[ ]:


df_output = []
selected_tp = df_stimulus.loc[df_stimulus['soft solenoid']>0].index
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: 1 if x<=5519 else 2)
df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'soft solenoid_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'soft_solenoid_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['green LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: 1 if x<=12*60*100 else 2)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'green LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p-unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['red LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = np.arange(len(starts))

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'red LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['blue LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//10000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'blue LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['purple LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//1000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'purple LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['solenoid']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//10000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'solenoid_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['MP3']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//10000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'MP3_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['fs_15_20s']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//5000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'fs_15_20s_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['white LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//5000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'white LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


selected_tp = df_stimulus.loc[df_stimulus['UV LED']>0].index
#selected_tp = selected_tp[selected_tp>12*6000]
starts = []
starts.append(selected_tp[0])
ends = []
for i in range(len(selected_tp)):
    if selected_tp[i]-selected_tp[i-1]>1:
        ends.append(selected_tp[i-1])
        starts.append(selected_tp[i])
ends.append(selected_tp[-1])
tp_temp = pd.DataFrame({'starts':starts,'ends':ends})
tp_temp['event_no'] = tp_temp['ends'].apply(lambda x: x//5000)

df_res = []
df_comp = []
for i in tp_temp.event_no.unique():
    ss_start = tp_temp.loc[tp_temp['event_no']==i].starts.min()
    ss_end = tp_temp.loc[tp_temp['event_no']==i].ends.max()
    sda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[:48, :].sum(axis=1).to_list()
    vda_temp = df_std_sv.loc[:, ss_start:ss_end].iloc[48:, :].sum(axis=1).to_list()
    df_comp_temp = pd.DataFrame({'SDA':sda_temp, 'VDA':vda_temp}).melt()
    df_comp_temp.columns = ['treatment', 'mi']
    df_output.append(df_comp_temp.rename(columns = {'mi':'UV LED_'+str(list(tp_temp.event_no.unique()).index(i)+1)}))
    df_comp_temp['param'] = 'event_'+str(i)
    res_temp = pg.kruskal(df_comp_temp, dv = 'mi', between = 'treatment')
    df_comp.append(df_comp_temp)
    df_res.append(res_temp)
df_res = pd.concat(df_res)
df_res.index = tp_temp.event_no.unique()
df_comp = pd.concat(df_comp)
df_res['padj'] = pg.multicomp(df_res['p_unc'])[1]
df_res


# In[ ]:


boxplot_accum_dpixel(df_comp)


# In[ ]:


df_temp = pd.concat(df_output,axis=1)
df_temp = df_temp.loc[:, ~df_temp.columns.duplicated(keep='first')]
df_temp.columns = df_temp.columns.str.replace('soft solenoid_', 'weak tap_')
df_temp.columns = df_temp.columns.str.replace('solenoid_', 'strong tap_')

output_dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/doc/submission_2025/Supplementary_tables/'
fn='Table S9 Behavior data of multi-stimulus assay.xlsx'
with pd.ExcelWriter(
        output_dir+fn,
        mode="a",
        engine="openpyxl",
        if_sheet_exists="replace",
    ) as writer:
    df_temp.to_excel(writer, sheet_name="Cumulative_MI", index=False)
    
df_temp

