use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use array_lib::io_cfl::{read_cfl, write_cfl};
use array_lib::num_complex::Complex32;
use clap::Parser;
use unwrap_laplacian::unwrap_laplace;
use rayon::prelude::*;

#[derive(Parser,Debug)]
struct Args {
    /// input .nhdr or .nrrd
    img_cfl:PathBuf,

    /// output .nhdr
    output_cfl:PathBuf,

    #[clap(short,long)]
    /// voxel size
    vox_size:Vec<f32>,

    #[clap(short,long)]
    /// treat z dim as individual slices
    slice_mode:bool,

    #[clap(short,long)]
    /// input is real-valued frequency vs. complex values
    frequecy_mode:bool,
}

fn main() {

    let args = Args::parse();

    let (x,dims) = read_cfl(&args.img_cfl);

    let sx = args.vox_size.get(0).cloned().unwrap_or(1f32);
    let sy = args.vox_size.get(1).cloned().unwrap_or(1f32);
    let sz = args.vox_size.get(2).cloned().unwrap_or(1f32);

    let (nb, [nx,ny,nz]) = if args.slice_mode {
        let [nx,ny,_] = dims.shape3();
        (dims.numel() / (nx * ny),[nx,ny,1])
    }else {
        let [nx,ny,nz] = dims.shape3();
        ( dims.numel() / (nx * ny *nz), [nx, ny, nz] )
    };

    println!("shape: {:?}",[nx,ny,nz]);
    println!("n batches: {}", nb);

    let f:Vec<_> = if args.frequecy_mode {
        x.into_iter().map(|x| x.re).collect()
    }else {
        x.into_iter().map(|x| x.to_polar().1 ).collect()
    };

    let mut result = vec![Complex32::ZERO;f.len()];

    let f_iter = f.par_chunks_exact(nx*ny*nz);
    let r_iter = result.par_chunks_exact_mut(nx*ny*nz);

    let count = AtomicUsize::new(0);
    f_iter.zip(r_iter).enumerate().for_each(|(i,(f,r))|{
        let tmp = unwrap_laplace(&f, &[nx,ny,nz], &[sx,sy,sz]);
        r.iter_mut().zip(tmp.into_iter()).for_each(|(r,t)| r.re = t);
        let c = count.fetch_add(1,Ordering::Relaxed);
        println!("completed batch {} of {}", c + 1,nb);
    });

    println!("writing to {}",args.output_cfl.display());
    write_cfl(&args.output_cfl,&result,dims);

}
