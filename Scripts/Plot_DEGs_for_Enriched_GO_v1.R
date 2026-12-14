##===========================##
## 1.Bar Plot Enriched GO terms ##
##===========================##

go_res<-readRDS('./processed_data/GOEA/goea_de_hgene_all_v3.rds')
target_terms<-c('GO:0005184','GO:0007218','GO:0098992','HPA:0260141','hsa04080')
df_plot<-go_res[go_res$ID %in% target_terms,]
df_plot <- df_plot[order(df_plot$Source),]
df_plot$log10_pvalue<-log(df_plot$padj,base=10)*(-1)
df_plot$color<-c("#003f5c","#58508d","#bc5090","#ff6361","#ffa600")
fig <- plot_ly(width=600, height = 600, 
               df_plot, x = ~Term_Name, y = ~log10_pvalue, type = 'bar', name = '',
               marker=list(color = df_plot$color))%>%
  layout(margin = list(l = 0,r = 0,b = 0,t = 0),
         yaxis = list(title = '',showticks=T,showticklabels=F,showgrid=F), xaxis = list(categoryarray=~Term_Name,title='',showticklabels=F)
  )
fig

##===========================================================##
## 2. Plot DE heatmap for genes of the top enriched GO terms ##
##===========================================================##
de_log2fc <- readRDS('./processed_data/de_log2fc_v1.rds') 
df_deg <- readRDS('./processed_data/df_deg_v1.rds')
df_deg<-df_deg[df_deg$class!='doublet',]
hgenes<-unique(unlist(strsplit(go_res[go_res$ID %in% target_terms,]$DEgenes,"\\|"), recursive = FALSE))
target_genes<-bg_genes[bg_genes$human_ens%in%hgenes & bg_genes$zebrafish_ens%in%str_split_i(df_deg$gene,"-",-1), ]
de_target_genes<-df_deg[str_split_i(df_deg$gene,"-",-1) %in% target_genes$zebrafish_ens,]
de_target_genes<-de_target_genes[grepl('-',de_target_genes$gene),]

npp_cluster_order <- unique(de_target_genes[order(de_target_genes$cluster),]$cluster)
npp_gene_order <- unique(de_target_genes[order(de_target_genes$cluster),]$gene)
npp_gene_order<-unlist(lapply(npp_gene_order, function(x)ifelse(x %in% rownames(de_log2fc), x,rownames(de_log2fc)[grepl(str_split_i(x,'-',2),rownames(de_log2fc))])))

p<-heatmaply(de_log2fc[npp_gene_order,npp_cluster_order],
             width=300, height=500,
             dendrogram = 'none',show_dendrogram = c(FALSE, TRUE),
             showticklabels=FALSE,grid_gap = 0.5,
             colors = c(as.vector(paletteer_c("ggthemes::Red-Blue Diverging", 30))[1:3],'#EBE0D9', as.vector(paletteer_c("ggthemes::Red-Blue Diverging", 30))[28:30]),
             limits = c(-8,8),
             margins = c(0,0,60,0),colorbar_xanchor='middle',colorbar_yanchor='top',
             colorbar_xpos=1.0, colorbar_ypos=1.2,plot_method="plotly",colorbar_thickness=20,colorbar_len=0.2
             #ColSideColors = col_colors, 
             #RowSideColors = c(rep('#60ddc8',163),rep('#dd6075',91)),
             #subplot_heights=c(0.02,0.98),subplot_widths=c(0.98,0.02)
)
p$x$layout$showlegend<-FALSE
p$x$layout$xaxis2$ticktext<-""
p$x$layout$yaxis$ticktext<-""
p
