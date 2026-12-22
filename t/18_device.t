use v5.40;
use Test2::V0;
use lib 't/lib';
use PerCUDATest;
use File::Temp ();
use PerCUDA    qw(configure synchronize);

my $NAN = 9**9**9 / 9**9**9;

sub scale : GPU ($u, $v, $k) { my ($i, $j) = thread_index(); $v->[$i][$j] = $u->[$i][$j] * $k }

# The contents of device arrays after set, fill, copy_from and clone, per
# engine and type: both engines must give exactly the same values.
my %result;
for my $engine (both_engines()) {
    subtest $engine => sub {
        my $pc = PerCUDA->context(engine => $engine);
        for my $type (qw(int float double)) {
            my $a = $pc->array(type => $type, dims => [ 2, 3 ]);
            ref_is $a->fill(2.7), $a, 'fill returns the array';
            my $b = $a->clone;
            ref_is $a->set([ [ 1.1, -2.9, 3 ], [ 4, 0.1, -0.5 ] ]), $a, 'set returns the array';
            my $c = $pc->array(type => $type, dims => [ 2, 3 ]);
            ref_is $c->copy_from($a), $c, 'copy_from returns the array';
            $a->fill(-1);    # the copy and the clone are independent of $a
            $result{$engine}{$type} = {
                a     => $a->get,
                clone => $b->get,
                copy  => $c->get,

                # odd sizes exercise the doubling copies of a double fill
                map { ("fill$_" => $pc->array(type => $type, dims => [$_])->fill(-0.1)->get) } 1, 3, 100003,
            };
            is $result{$engine}{$type}{fill100003}[-1], $result{$engine}{$type}{fill100003}[0],
                "$type: fill reaches the last element";
        }
        is $pc->array(type => 'double', dims => [1])->fill('1.50')->get->[0] . '', '1.5',
            'fill stores a number, not the string';
        my $nz = unpack 'd', pack 'Q', 1 << 63;
        for my $type (qw(float double)) {
            my $z = $pc->array(type => $type, dims => [3])->fill($nz)->get;
            is [ map { unpack 'Q', pack 'd', $_ } @$z ], [ (1 << 63) x 3 ], "$type fill keeps -0.0";
        }
        is $pc->array(type => 'int', dims => [2])->fill($nz)->get, [ 0, 0 ], 'int fill of -0.0 is 0';
        my $f = $pc->array(type => 'float', dims => [2])->fill($NAN);
        ok((grep { $_ != $_ } @{ $f->get }) == 2, 'fill with nan');

        my $int = $pc->array(type => 'int', dims => [ 2, 3 ]);
        is $int->get,                                         [ [ 0,  0, 0 ], [ 0, 0, 0 ] ], 'zeros before fill';
        is $int->fill(2.7)->get,                              [ [ 2,  2, 2 ], [ 2, 2, 2 ] ], 'int fill truncates';
        is $int->set([ [ 1.9, -1.9, 0 ], [ 7, 8, 9 ] ])->get, [ [ 1, -1, 0 ], [ 7, 8, 9 ] ], 'int set truncates';

        # out of the 32-bit range, as the GPU stores ints: the low 32 bits,
        # nan and -inf as 0, inf as -1
        my $inf = 9**9**9;
        is $int->set([ [ 1e10, -1e10, 2147483648 ], [ $inf, -$inf, $NAN ] ])->get,
            [ [ 1410065408, -1410065408, -2147483648 ], [ -1, 0, 0 ] ], 'int set wraps at 32 bits';
        is [ map { $int->fill($_)->get->[0][0] } 1e10, 1e19, $inf, -$inf, $NAN ], [ 1410065408, -1981284352, -1, 0, 0 ],
            'int fill wraps at 32 bits';
        is $pc->array([ 1e10, 3 ], type => 'int')->get, [ 1410065408, 3 ], 'array() wraps ints at 32 bits';

        # runs see contents set in place
        my $r = $pc->kernel(source => \&scale);
        my $u = $pc->array(type => 'float', dims => [ 2, 2 ])->fill(1);
        my $v = $pc->array(type => 'float', dims => [ 2, 2 ]);
        $r->run($u, $v, 3);
        is $v->get, [ [ 3, 3 ], [ 3, 3 ] ], 'run reads a filled array';
        $u->set([ [ 1, 2 ], [ 3, 4 ] ]);
        $r->run($u, $v, 2);
        is $v->get, [ [ 2, 4 ], [ 6, 8 ] ], 'run reads the new contents after set';
        $u->copy_from($v);
        $r->run($u, $v, 0.5);
        is $v->get, [ [ 1, 2 ], [ 3, 4 ] ], 'run reads the contents after copy_from';
        ref_is $u->copy_from($u), $u, 'copying an array onto itself does nothing';

        like dies { $u->set([ [ 1, 2, 3 ] ]) }, qr/set needs an array of dims \[2 2\], not \[1 3\] at \Q${\__FILE__}/,
            'set checks the dims';
        like dies { $u->set(5) },    qr/set needs a nested array or ndarray/,  'set needs an array';
        like dies { $u->fill('x') }, qr/fill needs a number/,                  'fill needs a number';
        like dies { $u->fill([]) },  qr/fill needs a number/,                  'fill needs a number, not a reference';
        like dies { $u->copy_from([]) }, qr/copy_from needs a PerCUDA::Array/, 'copy_from needs a device array';
        like dies { $u->copy_from($pc->array(type => 'int', dims => [ 2, 2 ])) },
            qr/cannot copy a int array to a float array/, 'copy_from checks the type';
        like dies { $u->copy_from($pc->array(type => 'float', dims => [4])) },
            qr/cannot copy an array of dims \[4\] to one of dims \[2 2\]/, 'copy_from checks the dims';

        # synchronize and device
        ok lives { $pc->synchronize; $r->synchronize }, 'synchronize';
        if ($engine eq 'gpu') {
            my $device = $r->device;
            like $device,
                {
                ordinal            => 0,
                name               => qr/\S/,
                compute_capability => qr/\A[0-9]+\.[0-9]+\z/,
                total_memory       => qr/\A[0-9]+\z/,
                free_memory        => qr/\A[0-9]+\z/,
                },
                'device describes the GPU';
            is $pc->device->{name}, $device->{name}, 'the context reports the same device';
        }
        else {
            is $r->device,  undef, 'no device on the perl engine';
            is $pc->device, undef, 'no device for a perl context';
        }
    };
}
is $result{gpu}, $result{perl}, 'set, fill, copy_from and clone give the same values on both engines'
    if gpu_available();

subtest 'mixed engines' => sub {
    skip_all 'no GPU' unless gpu_available();
    my $g = PerCUDA->context(engine => 'gpu')->array(type => 'float', dims => [2]);
    my $p = PerCUDA->context(engine => 'perl')->array(type => 'float', dims => [2]);
    like dies { $g->copy_from($p) }, qr/cannot copy a perl array to a gpu array/, 'copy_from checks the engine';
};

subtest 'devices' => sub {
    my @devices = PerCUDA->devices;
    is scalar(@devices) > 0, gpu_available() ? T() : F(), 'devices lists the GPUs';
    is $devices[0]{ordinal}, 0,                           'with their ordinal' if @devices;
};

subtest 'synchronize as a function' => sub {
    configure(engine => 'perl');
    ok lives { synchronize() },          'synchronize() for the package configuration';
    ok lives { PerCUDA::synchronize() }, 'PerCUDA::synchronize()';
};

subtest 'why there is no GPU' => sub {

    # A CUDA::DriverAPI older than its object API has no device method.
    my $dir = File::Temp->newdir;
    mkdir "$dir/CUDA" or die $!;
    open my $fh, '>', "$dir/CUDA/DriverAPI.pm" or die $!;
    print {$fh} qq{package CUDA::DriverAPI;\nour \$VERSION = "0.01";\nsub new { die }\n1;\n};
    close $fh;
    my $code = q{
        use PerCUDA ();
        print PerCUDA->context->engine, scalar(() = PerCUDA->devices), "\n";
        eval { PerCUDA->context(engine => 'gpu') };
        print $@;
    };
    local $ENV{PERL5OPT};    # a -M module could load CUDA::DriverAPI before the fake one
    open my $pipe, '-|', $^X, "-I$dir", '-Ilib', '-e', $code or die $!;
    my $out = do { local $/; <$pipe> };
    close $pipe;
    like $out, qr/\Aperl0\n/, 'the default engine falls back to perl, and no devices are listed';
    like $out,
        qr/no usable GPU \(device 0\): this CUDA::DriverAPI \(0\.01\) is older than its object API; update it at -e line/,
        'engine => gpu says why';

    like dies { PerCUDA->context(engine => 'gpu', device => 999) },
        qr/no usable GPU \(device 999\): .*CUDA_ERROR_INVALID_DEVICE.* at \Q${\__FILE__}/, 'an invalid device says why'
        if gpu_available();
};

done_testing;
